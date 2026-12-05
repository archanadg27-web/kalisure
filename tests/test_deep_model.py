"""Tests for the PyTorch model and training loop. Skipped automatically if PyTorch is not installed.

NOTE: these were written WITHOUT being able to run them (the authoring sandbox has no PyTorch).
If one fails, send the full error message: it may be a bug in the test or in the code.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from kalisure.deep_model import KaliNet, build_model, count_parameters
from kalisure.deep_train import TrainedModel, train_model
from kalisure.utils import load_config

CFG = load_config()
MCFG = {**CFG["deep"]["model"], "stem_channels": 8, "channels": [8, 16], "strides": [2, 2]}   # tiny: fast tests
TCFG = {**CFG["deep"]["train"], "max_epochs": 4, "batch_size": 16, "patience": 50,
        "augment": {"time_shift_s": 0.1, "noise_sd": 0.01}}
T = 500


def _toy(n=120, seed=0, k_range=(3.5, 7.5)):
    """1-lead toy ECGs: a Gaussian bump whose HEIGHT encodes potassium, at a random position, plus noise."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(*k_range, n)
    t = np.arange(T)
    X = np.empty((n, 1, T), np.float32)
    for i in range(n):
        c = rng.integers(100, T - 100)
        X[i, 0] = 0.1 * (k[i] - 3.5) * np.exp(-0.5 * ((t - c) / 12.0) ** 2) + rng.normal(0, 0.02, T)
    return X, k


@pytest.mark.parametrize("n_leads", [1, 12])
@pytest.mark.parametrize("attention", ["none", "pool"])
def test_forward_shapes_and_size(n_leads, attention):
    model = build_model(n_leads, {**CFG["deep"]["model"], "attention": attention}).eval()
    out = model(torch.randn(4, n_leads, 2500))
    assert out["k"].shape == (4,) and out["logit"].shape == (4,)
    assert torch.isfinite(out["k"]).all() and torch.isfinite(out["logit"]).all()
    assert count_parameters(model) < 1_000_000                       # "lightweight"


def test_attention_weights_sum_to_one_over_time():
    model = build_model(1, {**CFG["deep"]["model"], "attention": "pool"}).eval()
    out = model(torch.randn(3, 1, 2500), return_attention=True)
    assert out["attention"].shape == (3, 157)
    assert torch.allclose(out["attention"].sum(dim=1), torch.ones(3), atol=1e-5)
    plain = build_model(1, CFG["deep"]["model"]).eval()
    assert "attention" not in plain(torch.randn(2, 1, 2500), return_attention=True)


def test_bad_architecture_arguments_rejected():
    with pytest.raises(ValueError):
        KaliNet(1, channels=(8, 16), strides=(2,))
    with pytest.raises(ValueError):
        KaliNet(1, attention="transformer")


def test_training_learns_a_simple_signal():
    X, k = _toy(160, seed=0)
    Xv, kv = _toy(60, seed=1)
    tcfg = {**TCFG, "max_epochs": 25, "lr": 3e-3}
    tm = train_model(X, k, Xv, kv, MCFG, tcfg, seed=0, fs=250.0, verbose=False)
    pred = tm.predict(Xv)
    mae = np.abs(pred["k"] - kv).mean()
    floor = np.abs(kv - k.mean()).mean()
    assert mae < 0.85 * floor, f"MAE {mae:.2f} vs mean-predictor {floor:.2f}"      # lenient on purpose
    assert tm.history["train_loss"].iloc[-1] < tm.history["train_loss"].iloc[0]
    assert set(pred) == {"k", "logit", "p_severe"} and ((pred["p_severe"] >= 0) & (pred["p_severe"] <= 1)).all()


def test_same_seed_gives_identical_weights_and_different_seed_does_not():
    X, k = _toy(64, seed=2)
    Xv, kv = _toy(32, seed=3)
    a = train_model(X, k, Xv, kv, MCFG, TCFG, seed=5, fs=250.0, verbose=False, device="cpu")
    b = train_model(X, k, Xv, kv, MCFG, TCFG, seed=5, fs=250.0, verbose=False, device="cpu")
    c = train_model(X, k, Xv, kv, MCFG, TCFG, seed=6, fs=250.0, verbose=False, device="cpu")
    sa, sb, sc = a.model.state_dict(), b.model.state_dict(), c.model.state_dict()
    assert all(torch.equal(sa[key], sb[key]) for key in sa)
    assert any(not torch.equal(sa[key], sc[key]) for key in sa)


def test_early_stopping_stops_and_restores_the_best_epoch():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (80, 1, T)).astype(np.float32)               # pure noise: nothing to learn
    k = rng.uniform(3.5, 7.5, 80)
    Xv = rng.normal(0, 1, (40, 1, T)).astype(np.float32)
    kv = rng.uniform(3.5, 7.5, 40)
    tcfg = {**TCFG, "max_epochs": 40, "patience": 3}
    tm = train_model(X, k, Xv, kv, MCFG, tcfg, seed=0, fs=250.0, verbose=False)
    assert len(tm.history) < 40                                        # it stopped early
    assert tm.best_epoch == int(tm.history["val_loss"].idxmin()) + 1   # and remembers the best epoch
    # the restored model really is the best one: re-evaluating it reproduces that epoch's validation MAE
    mae = np.abs(tm.predict(Xv)["k"] - kv).mean()
    assert mae == pytest.approx(tm.history["val_mae_mEq"].min(), abs=0.02)


def test_odd_batch_remainder_does_not_crash_batchnorm():
    X, k = _toy(65, seed=4)                                            # 65 = 4*16 + 1 -> last batch has ONE ECG
    Xv, kv = _toy(20, seed=5)
    train_model(X, k, Xv, kv, MCFG, {**TCFG, "max_epochs": 1}, seed=0, fs=250.0, verbose=False)


def test_no_severe_cases_in_training_data_still_trains():
    X, k = _toy(64, seed=6, k_range=(3.5, 5.5))                       # nobody >= 6.0
    Xv, kv = _toy(20, seed=7, k_range=(3.5, 5.5))
    tm = train_model(X, k, Xv, kv, MCFG, {**TCFG, "max_epochs": 2}, seed=0, fs=250.0, verbose=False)
    assert np.isfinite(tm.predict(Xv)["p_severe"]).all()


def test_checkpoint_roundtrip_gives_identical_predictions(tmp_path):
    X, k = _toy(64, seed=8)
    Xv, kv = _toy(20, seed=9)
    tm = train_model(X, k, Xv, kv, MCFG, {**TCFG, "max_epochs": 2}, seed=0, fs=250.0, verbose=False, device="cpu")
    path = tmp_path / "m.pt"
    tm.save(path)
    loaded = TrainedModel.load(path, device="cpu")
    a, b = tm.predict(Xv), loaded.predict(Xv)
    assert np.allclose(a["k"], b["k"], atol=1e-5) and np.allclose(a["p_severe"], b["p_severe"], atol=1e-6)
    assert loaded.best_epoch == tm.best_epoch and isinstance(loaded.history, pd.DataFrame)


def test_scalers_use_only_fitting_data():
    X, k = _toy(64, seed=10)
    Xv, kv = _toy(20, seed=11)
    Xv_big = Xv * 100                                                  # wildly different validation data
    tm = train_model(X, k, Xv_big, kv, MCFG, {**TCFG, "max_epochs": 1}, seed=0, fs=250.0, verbose=False)
    assert tm.lead_scaler.std_[0] == pytest.approx(X.std(), rel=0.01)
    assert tm.target_scaler.mean_ == pytest.approx(k.mean(), rel=1e-6)
