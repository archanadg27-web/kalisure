"""Stage 5b: the deep model - a lightweight 1D residual network (needs PyTorch).

Input   (batch, leads, time)   leads = 12, or 1 for Lead I / Lead II; time = 2500 samples (10 s at 250 Hz)
Output  dict with
          "k"      standardised potassium estimate  (turn into mEq/L with TargetScaler.inverse)
          "logit"  severe-hyperkalemia logit        (probability = sigmoid(logit))

Architecture (about 0.4 million parameters, deliberately small: we have ~1,000 training ECGs, not millions)

    stem      Conv(leads -> 24, kernel 15, stride 2) + BatchNorm + ReLU                 2500 -> 1250
    stage 1   ResBlock(24 -> 32,  stride 2)                                              1250 -> 625
    stage 2   ResBlock(32 -> 64,  stride 2)                                               625 -> 313
    stage 3   ResBlock(64 -> 96,  stride 2)                                               313 -> 157
    stage 4   ResBlock(96 -> 128, stride 1)                                               157 -> 157
    pooling   average+max over time   (attention="none")
              OR learned attention pooling   (attention="pool")
    head      Linear -> ReLU -> Dropout -> Linear(2)   -> (potassium, severe logit)

A residual block is: Conv-BN-ReLU-Dropout-Conv-BN, added to a shortcut of the input, then ReLU. The
shortcut makes deep stacks easy to train: each block only has to learn a correction.

Attention pooling = a small learned score for every time step, softmax-normalised over time, then a weighted
average. It lets the model focus on some parts of the ECG. CAUTION: attention weights show where the model
LOOKS, not what drives its prediction. Stage 7 uses Integrated Gradients for attribution, not these weights.

Sequence-length arithmetic (conv output = floor((L + 2*pad - kernel)/stride) + 1, pad = kernel // 2):
    stem 2500 -> 1250; stride-2 blocks 1250 -> 625 -> 313 -> 157; shortcut 1x1 conv with the same stride gives
    the same lengths, so the residual addition always has matching shapes.
"""

from __future__ import annotations

import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int, dropout: float) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU()
        if c_in == c_out and stride == 1:
            self.shortcut: nn.Module = nn.Identity()
        else:                                           # match channels and length with a 1x1 convolution
            self.shortcut = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(self.act(self.bn1(self.conv1(x))))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.shortcut(x))


class AttentionPool(nn.Module):
    """Softmax-weighted average over time with learned weights."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.score(h), dim=-1)        # (B, 1, T), sums to 1 over time
        return (h * w).sum(dim=-1), w.squeeze(1)        # (B, C), (B, T)


class KaliNet(nn.Module):
    def __init__(self, n_leads: int, stem_channels: int = 24, channels=(32, 64, 96, 128),
                 strides=(2, 2, 2, 1), kernel: int = 7, dropout: float = 0.2,
                 attention: str = "none", head_hidden: int = 64) -> None:
        super().__init__()
        if len(channels) != len(strides):
            raise ValueError("channels and strides must have the same length")
        if attention not in ("none", "pool"):
            raise ValueError("attention must be 'none' or 'pool'")
        self.attention = attention
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, stem_channels, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(stem_channels), nn.ReLU())
        blocks, c_prev = [], stem_channels
        for c, s in zip(channels, strides):
            blocks.append(ResBlock(c_prev, c, s, kernel, dropout))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        self.pool = AttentionPool(c_prev) if attention == "pool" else None
        feat = c_prev if attention == "pool" else 2 * c_prev        # average + max pooling doubles the features
        self.head = nn.Sequential(nn.Linear(feat, head_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, 2))

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> dict:
        h = self.blocks(self.stem(x))                               # (B, C, T')
        attn = None
        if self.pool is not None:
            feats, attn = self.pool(h)
        else:
            feats = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        out = self.head(feats)
        result = {"k": out[:, 0], "logit": out[:, 1]}
        if return_attention and attn is not None:
            result["attention"] = attn
        return result


def build_model(n_leads: int, mcfg: dict) -> KaliNet:
    """Create a KaliNet from the `deep.model` block of config.yaml."""
    return KaliNet(n_leads, stem_channels=mcfg["stem_channels"], channels=tuple(mcfg["channels"]),
                   strides=tuple(mcfg["strides"]), kernel=mcfg["kernel"], dropout=mcfg["dropout"],
                   attention=mcfg["attention"])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
