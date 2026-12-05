"""Tests for Integrated Gradients and weight randomization. Skipped without PyTorch + Captum.

NOTE: written WITHOUT being able to run them (the authoring sandbox has no PyTorch). If one fails, send the
full error: it may be a bug in the test or in the code.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("captum")
from torch import nn

from kalisure.deep_model import build_model
from kalisure.explain import RANDOMIZATION_LEVELS, integrated_gradients, randomize_weights
from kalisure.explain_metrics import attribution_share, rank_correlation
from kalisure.utils import load_config

CFG = load_config()
T = 500


class _Linear(nn.Module):
    """k = sum(w * x) with weight only on samples 200..260: IG of a linear model is exactly x * w."""

    def __init__(self):
        super().__init__()
        self.w = torch.zeros(1, T)
        self.w[:, 200:260] = 1.0

    def forward(self, x, return_attention=False):
        k = (x * self.w).sum(dim=(1, 2))
        return {"k": k, "logit": k}


def test_ig_on_a_linear_model_is_exact_and_lands_in_the_right_window():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(4, 1, T)).astype(np.float32)
    # integrated_gradients wraps with _Output, which only needs model(x)[output]
    a, delta = integrated_gradients(_Linear(), Z, "k", n_steps=8)
    expected = Z * _Linear().w.numpy()[None]
    assert np.allclose(a, expected, atol=1e-4)
    mask = np.zeros(T, bool)
    mask[200:260] = True
    assert attribution_share(a[0], mask)["share"] == pytest.approx(1.0, abs=1e-6)
    assert np.abs(delta).max() < 1e-3


def test_ig_completeness_on_the_real_architecture():
    torch.manual_seed(0)
    m = build_model(1, {**CFG["deep"]["model"], "stem_channels": 8, "channels": [8, 16], "strides": [2, 2]}).eval()
    Z = np.random.default_rng(1).normal(size=(3, 1, T)).astype(np.float32)
    a, delta = integrated_gradients(m, Z, "k", n_steps=64)
    with torch.no_grad():
        fx = m(torch.from_numpy(Z))["k"].numpy()
        f0 = m(torch.zeros(3, 1, T))["k"].numpy()
    assert np.allclose(a.sum(axis=(1, 2)), fx - f0, atol=0.05 + 0.05 * np.abs(fx - f0).max())


def test_randomization_changes_weights_only_in_the_chosen_parts_and_is_reproducible():
    torch.manual_seed(0)
    m = build_model(1, CFG["deep"]["model"]).eval()
    r = randomize_weights(m, "head", seed=1)
    assert not torch.equal(m.head[0].weight, r.head[0].weight)
    assert torch.equal(m.stem[0].weight, r.stem[0].weight)
    assert torch.equal(m.blocks[0].conv1.weight, r.blocks[0].conv1.weight)
    full = randomize_weights(m, "stem", seed=1)
    assert not torch.equal(m.stem[0].weight, full.stem[0].weight)
    assert not torch.equal(m.blocks[0].conv1.weight, full.blocks[0].conv1.weight)
    assert torch.equal(randomize_weights(m, "stem", seed=1).head[0].weight, full.head[0].weight)
    assert not r.training                                                   # eval mode
    with pytest.raises(ValueError):
        randomize_weights(m, "nope")
    assert len(RANDOMIZATION_LEVELS) == 6


def test_randomized_model_gives_different_attributions():
    torch.manual_seed(0)
    m = build_model(1, {**CFG["deep"]["model"], "stem_channels": 8, "channels": [8, 16], "strides": [2, 2]}).eval()
    Z = np.random.default_rng(2).normal(size=(2, 1, T)).astype(np.float32)
    a, _ = integrated_gradients(m, Z, "k", n_steps=16)
    b, _ = integrated_gradients(randomize_weights(m, "stem", seed=3), Z, "k", n_steps=16)
    assert rank_correlation(a, b) < 0.9
