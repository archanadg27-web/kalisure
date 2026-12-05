"""Stage 5c: training loop for KaliNet (needs PyTorch).

What it does
  * Trains on the FITTING patients; early-stops on the VALIDATION patients (carved out of train, see
    splits.split_train_validation). Calibration and test ECGs are never seen here.
  * Loss = Huber(potassium, standardised)  +  severe_loss_weight * BCE(severe logit)  with a positive-class
    weight so the rare severe class is not ignored. Huber (not squared error) so a few extreme potassium
    values do not dominate.
  * AdamW + gradient clipping + ReduceLROnPlateau. Light augmentation (random circular time shift + small noise).
  * Early stopping: after `patience` epochs without a better validation loss, stop and RESTORE the best weights.
  * Reproducible: one seed controls weight initialisation, batch order and augmentation. On a CPU two runs
    with the same seed give identical weights (a test checks this). On a GPU, tiny differences can remain
    because some GPU operations are not exactly reproducible - say so in the paper if you train on a GPU.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit

from .deep_data import LeadScaler, TargetScaler, auto_pos_weight, severe_labels
from .deep_model import KaliNet, build_model, count_parameters
from .utils import set_seed


def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainedModel:
    model: KaliNet
    lead_scaler: LeadScaler
    target_scaler: TargetScaler
    mcfg: dict
    n_leads: int
    seed: int
    best_epoch: int
    history: pd.DataFrame
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 128) -> dict[str, np.ndarray]:
        """X: raw cleaned ECGs (N, C, T) in mV (from deep_data.to_model_array).
        Returns {"k": potassium in mEq/L, "p_severe": probability, "logit": severe logit}."""
        self.model.eval()
        Z = torch.from_numpy(self.lead_scaler.transform(X))
        ks, logits = [], []
        for i in range(0, len(Z), batch_size):
            out = self.model(Z[i:i + batch_size].to(self.device))
            ks.append(out["k"].cpu().numpy())
            logits.append(out["logit"].cpu().numpy())
        k_std, logit = np.concatenate(ks), np.concatenate(logits)
        return {"k": self.target_scaler.inverse(k_std), "logit": logit.astype(np.float64),
                "p_severe": expit(logit.astype(np.float64))}          # expit = overflow-safe sigmoid

    def save(self, path) -> None:
        """Checkpoint with plain Python types only, so it loads with torch.load(weights_only=True)."""
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "mcfg": self.mcfg, "n_leads": self.n_leads, "seed": self.seed, "best_epoch": self.best_epoch,
            "lead_std": self.lead_scaler.to_list(),
            "k_mean": self.target_scaler.mean_, "k_std": self.target_scaler.std_,
            "history": self.history.to_dict(orient="list"),
        }, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> "TrainedModel":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        dev = pick_device(device)
        model = build_model(ck["n_leads"], ck["mcfg"])
        model.load_state_dict(ck["state_dict"])
        model.to(dev).eval()
        return cls(model, LeadScaler.from_list(ck["lead_std"]), TargetScaler(ck["k_mean"], ck["k_std"]),
                   ck["mcfg"], ck["n_leads"], ck["seed"], ck["best_epoch"], pd.DataFrame(ck["history"]), dev)


def _loss(out: dict, k_true: torch.Tensor, y_sev: torch.Tensor, pos_weight: torch.Tensor, lam: float):
    reg = F.huber_loss(out["k"], k_true, delta=1.0)
    clf = F.binary_cross_entropy_with_logits(out["logit"], y_sev, pos_weight=pos_weight)
    return reg + lam * clf, reg, clf


@torch.no_grad()
def _evaluate(model, Z, k, y, pos_weight, lam, device, k_std, batch_size=128):
    """Validation loss and potassium MAE (in mEq/L), no augmentation, no dropout."""
    model.eval()
    tot, n, abs_err = 0.0, len(Z), 0.0
    for i in range(0, n, batch_size):
        xb, kb, yb = Z[i:i + batch_size].to(device), k[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        out = model(xb)
        loss, _, _ = _loss(out, kb, yb, pos_weight, lam)
        tot += float(loss) * len(xb)
        abs_err += float((out["k"] - kb).abs().sum()) * k_std
    return tot / n, abs_err / n


def train_model(X_fit: np.ndarray, k_fit: np.ndarray, X_val: np.ndarray, k_val: np.ndarray,
                mcfg: dict, tcfg: dict, seed: int, severe_threshold: float = 6.0,
                device: str | None = None, max_epochs: int | None = None, verbose: bool = True,
                fs: float = 250.0) -> TrainedModel:
    """Train one KaliNet. X_* are (N, C, T) float arrays in mV (see deep_data.to_model_array).
    fs = sampling rate of X (Hz), only used to turn the time-shift augmentation from seconds into samples."""
    if len(X_fit) < 2 or len(X_val) < 1:
        raise ValueError("need at least 2 fitting and 1 validation ECG")
    set_seed(seed)                                                  # python, numpy, torch, cudnn
    dev = pick_device(device)
    n_leads = X_fit.shape[1]
    fs_hint = X_fit.shape[2]

    lead_scaler = LeadScaler().fit(X_fit)                           # statistics from FITTING data only
    target_scaler = TargetScaler().fit(k_fit)
    Zf = torch.from_numpy(lead_scaler.transform(X_fit))
    Zv = torch.from_numpy(lead_scaler.transform(X_val))
    kf = torch.from_numpy(target_scaler.transform(k_fit))
    kv = torch.from_numpy(target_scaler.transform(k_val))
    yf = torch.from_numpy(severe_labels(k_fit, severe_threshold))
    yv = torch.from_numpy(severe_labels(k_val, severe_threshold))

    pw = tcfg["pos_weight"]
    pos_weight = torch.tensor([auto_pos_weight(yf.numpy()) if pw == "auto" else float(pw)], device=dev)
    if verbose and float(yf.sum()) == 0:
        print("WARNING: no severe cases in the fitting data; the severe head cannot learn anything.")

    model = build_model(n_leads, mcfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=tcfg["lr_patience"])
    lam, bs, clip = tcfg["severe_loss_weight"], tcfg["batch_size"], tcfg["clip_norm"]
    shift_max = int(round(tcfg["augment"]["time_shift_s"] * fs))
    noise_sd = float(tcfg["augment"]["noise_sd"])
    gen = torch.Generator().manual_seed(seed)                       # controls batch order AND augmentation
    epochs = max_epochs or tcfg["max_epochs"]

    if verbose:
        print(f"[deep] {n_leads} lead(s), {count_parameters(model):,} parameters, device {dev}, "
              f"{len(Zf)} fit / {len(Zv)} val ECGs, input length {fs_hint}, attention={mcfg['attention']}")

    history, best_loss, best_state, best_epoch, wait = [], float("inf"), None, 0, 0
    n = len(Zf)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        run_loss, seen = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:                                        # BatchNorm cannot train on a batch of one
                continue
            xb, kb, yb = Zf[idx], kf[idx], yf[idx]
            if shift_max > 0:                                       # random circular time shift per ECG
                shifts = torch.randint(-shift_max, shift_max + 1, (len(idx),), generator=gen)
                xb = torch.stack([torch.roll(x, int(s), dims=-1) for x, s in zip(xb, shifts)])
            if noise_sd > 0:
                xb = xb + noise_sd * torch.randn(xb.shape, generator=gen)
            out = model(xb.to(dev))
            loss, _, _ = _loss(out, kb.to(dev), yb.to(dev), pos_weight, lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            run_loss += float(loss.detach()) * len(idx)
            seen += len(idx)

        val_loss, val_mae = _evaluate(model, Zv, kv, yv, pos_weight, lam, dev, target_scaler.std_)
        sched.step(val_loss)
        lr = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": run_loss / max(seen, 1), "val_loss": val_loss,
                        "val_mae_mEq": val_mae, "lr": lr})
        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
        if verbose:
            print(f"[deep] epoch {epoch:>3}  train {history[-1]['train_loss']:.4f}  val {val_loss:.4f}  "
                  f"val MAE {val_mae:.3f} mEq/L  lr {lr:.1e}{'  *best' if improved else ''}  ({time.time() - t0:.0f}s)")
        if wait >= tcfg["patience"]:
            if verbose:
                print(f"[deep] early stopping: no improvement for {wait} epochs; restoring epoch {best_epoch}")
            break

    if best_state is None:                                          # validation loss was NaN/inf in every epoch
        raise RuntimeError("Training diverged: the validation loss was never finite. "
                           "Try a lower learning rate (deep.train.lr) or check the input data for NaN.")
    model.load_state_dict(best_state)                               # restore the best weights, not the last
    model.eval()
    return TrainedModel(model, lead_scaler, target_scaler, mcfg, n_leads, seed, best_epoch,
                        pd.DataFrame(history), dev)
