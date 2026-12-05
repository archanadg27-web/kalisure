"""Stage 7b: Integrated Gradients (Captum) and the model-randomization sanity check (needs PyTorch + Captum).

Integrated Gradients (IG), in one paragraph
  IG attributes a model output to every input sample by averaging the gradient along a straight path from a
  BASELINE input to the real input and multiplying by (input - baseline). Baseline here = an all-zero ECG
  (a flat line at 0 mV, which is the natural "no signal" because the band-pass filter removes the DC level).
  Completeness: the attributions sum to f(x) - f(baseline). We report the gap ("convergence delta") so a
  too-small n_steps cannot hide.

Which output is explained?  "k" (the standardised potassium estimate) or "logit" (severe-hyperkalemia logit).
Attributions are in the model's INPUT space, i.e. after per-lead scaling by the standard deviation.

The model is always in eval mode (BatchNorm uses running statistics, dropout off), otherwise the gradients
would be noisy and different on every call.

Randomization sanity check (Adebayo et al., 2018)
  Re-initialise the model's weights layer by layer from the top (head first, stem last), recompute the
  attributions and compare with the trained model's. If the attribution map barely changes when the model
  has been destroyed, it reflects the input (edges, large amplitudes), not what the model learned, and
  must not be used as an explanation. We report the rank correlation and the T-wave share at each level;
  the share should fall towards chance and the correlation towards 0.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .deep_model import KaliNet

RANDOMIZATION_LEVELS = ("head", "blocks.3", "blocks.2", "blocks.1", "blocks.0", "stem")


class _Output(nn.Module):
    """Wrap the model so that forward() returns ONE number per ECG (what Captum needs)."""

    def __init__(self, model: KaliNet, output: str) -> None:
        super().__init__()
        if output not in ("k", "logit"):
            raise ValueError("output must be 'k' or 'logit'")
        self.model, self.output = model, output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[self.output]


def integrated_gradients(model: KaliNet, Z: np.ndarray, output: str = "k", n_steps: int = 32,
                         batch_size: int = 8, device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Z: scaled ECGs (N, C, T) float32. Returns (attributions (N, C, T), convergence_delta (N,))."""
    from captum.attr import IntegratedGradients
    model = model.to(device).eval()
    ig = IntegratedGradients(_Output(model, output))
    attrs, deltas = [], []
    for i in range(0, len(Z), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(Z[i:i + batch_size])).to(device).requires_grad_(True)
        a, d = ig.attribute(x, baselines=torch.zeros_like(x), n_steps=n_steps, method="gausslegendre",
                            return_convergence_delta=True)
        attrs.append(a.detach().cpu().numpy())
        deltas.append(d.detach().cpu().numpy().reshape(-1))
    return np.concatenate(attrs), np.concatenate(deltas)


def randomize_weights(model: KaliNet, upto: str, seed: int = 0) -> KaliNet:
    """Copy of `model` with the parts from the top down to `upto` re-initialised (cascading randomization).
    upto is one of RANDOMIZATION_LEVELS: 'head' only, 'blocks.3' = head + last block, ..., 'stem' = everything."""
    if upto not in RANDOMIZATION_LEVELS:
        raise ValueError(f"upto must be one of {RANDOMIZATION_LEVELS}")
    new = copy.deepcopy(model)
    n_blocks = len(new.blocks)
    targets = []
    for lvl in RANDOMIZATION_LEVELS[: RANDOMIZATION_LEVELS.index(upto) + 1]:
        if lvl == "head":
            targets.append(new.head)
        elif lvl == "stem":
            targets.append(new.stem)
        else:
            j = int(lvl.split(".")[1])
            if j < n_blocks:                                   # config may have fewer than 4 blocks
                targets.append(new.blocks[j])
        if new.pool is not None and lvl == "head":
            targets.append(new.pool)
    g = torch.manual_seed(seed)
    for t in targets:
        for m in t.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()                           # also resets BatchNorm running statistics
    return new.eval()
