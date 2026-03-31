"""ZeroCLIP-B MLP architecture."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroCLIPMLP(nn.Module):
    def __init__(self, D: int = 768, hidden: int = 256):
        super().__init__()
        self.D = D
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, D),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
