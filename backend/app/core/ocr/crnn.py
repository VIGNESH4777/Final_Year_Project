"""CRNN (CNN + BiLSTM + CTC) handwriting line recogniser.

Input : grayscale line image, 1 x 32 x W (dark ink on white, scaled to [0, 1])
Output: per-timestep character log-probabilities (T x B x C), decoded with CTC.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

CHARSET = (
    " abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789.,;:'\"!?()-/%+=&"
)
BLANK = 0  # CTC blank index; characters start at 1
IDX = {c: i + 1 for i, c in enumerate(CHARSET)}
IMG_H, IMG_W = 32, 256


def conv_block(cin, cout, pool=None):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class CRNN(nn.Module):
    def __init__(self, n_classes: int = len(CHARSET) + 1, hidden: int = 160):
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(1, 32, (2, 2)),      # 16 x W/2
            conv_block(32, 64, (2, 2)),     # 8  x W/4
            conv_block(64, 128),
            conv_block(128, 128, (2, 1)),   # 4  x W/4
            conv_block(128, 192),
            nn.Dropout2d(0.1),
            conv_block(192, 192, (2, 1)),   # 2  x W/4
            nn.Conv2d(192, 256, (2, 1)),    # 1  x W/4
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, dropout=0.2, batch_first=False)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):  # x: B x 1 x 32 x W
        f = self.cnn(x).squeeze(2)          # B x 256 x T
        f = f.permute(2, 0, 1)              # T x B x 256
        f, _ = self.rnn(f)
        return self.fc(f).log_softmax(-1)   # T x B x C


def encode(text: str) -> list[int]:
    return [IDX[c] for c in text if c in IDX]


def greedy_decode(logp: torch.Tensor) -> list[tuple[str, float]]:
    """logp: T x B x C -> list of (text, confidence)."""
    probs, best = logp.exp().max(-1)  # T x B
    out = []
    for b in range(best.shape[1]):
        seq, conf, prev = [], [], BLANK
        for t in range(best.shape[0]):
            k = int(best[t, b])
            if k != BLANK and k != prev:
                seq.append(CHARSET[k - 1])
                conf.append(float(probs[t, b]))
            prev = k
        out.append(("".join(seq), float(np.mean(conf)) if conf else 0.0))
    return out


def load_crnn(path, device="cpu") -> CRNN:
    model = CRNN()
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.eval().to(device)
