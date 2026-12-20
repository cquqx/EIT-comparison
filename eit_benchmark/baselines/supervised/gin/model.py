import torch
from torch import nn
from torch.nn import functional as F


class GIN(nn.Module):
    """Graph isomorphism network on the four-neighbor interior pixel graph."""

    def __init__(self, inside):
        super().__init__()
        self.register_buffer("mask", torch.as_tensor(inside).reshape(1, 1, 32, 32))
        self.lift = nn.Conv2d(3, 16, 1)
        self.epsilon = nn.Parameter(torch.zeros(4))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(16, 32, 1), nn.ReLU(), nn.Conv2d(32, 16, 1)) for _ in range(4)
        )
        self.readout = nn.Sequential(nn.Conv2d(16, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))

    def forward(self, features):
        h = self.lift(features) * self.mask
        for eps, block in zip(self.epsilon, self.blocks):
            padded = F.pad(h, (1, 1, 1, 1))
            neighbors = (
                padded[:, :, :-2, 1:-1]
                + padded[:, :, 2:, 1:-1]
                + padded[:, :, 1:-1, :-2]
                + padded[:, :, 1:-1, 2:]
            )
            h = block((1 + eps) * h + neighbors) * self.mask
        return self.readout(h) * self.mask
