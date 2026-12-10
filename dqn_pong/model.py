"""Dueling DQN sieť s prístupom k vnútorným aktiváciám (na vizualizáciu)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .env import OBS_DIM, N_ACTIONS


class DuelingQNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS,
                 hidden: tuple[int, int] = (128, 128), dropout: float = 0.0):
        super().__init__()
        h1, h2 = hidden
        self.l1 = nn.Linear(obs_dim, h1)
        self.n1 = nn.LayerNorm(h1)
        self.l2 = nn.Linear(h1, h2)
        self.n2 = nn.LayerNorm(h2)
        self.drop = nn.Dropout(dropout)
        self.value = nn.Linear(h2, 1)
        self.adv = nn.Linear(h2, n_actions)
        self.hidden = hidden

    def internals(self, x):
        h1 = torch.relu(self.n1(self.l1(x)))
        h2 = torch.relu(self.n2(self.l2(self.drop(h1))))
        v = self.value(h2)
        a = self.adv(h2)
        q = v + a - a.mean(dim=1, keepdim=True)
        return q, h1, h2, v, a

    def forward(self, x):
        return self.internals(x)[0]


class ExportWrapper(nn.Module):
    """Pre ONNX: vracia Q aj vnútorné vrstvy."""
    def __init__(self, net: DuelingQNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.internals(x)


def load_checkpoint(path, device="cpu") -> tuple[DuelingQNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = DuelingQNet(hidden=tuple(ck["hidden"]))
    net.load_state_dict(ck["model"])
    net.to(device).eval()
    return net, ck
