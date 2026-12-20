import math

import torch
from torch import nn

from ..coordinate import fit_field


class Sine(nn.Module):
    def __init__(self, features, width, first=False):
        super().__init__()
        self.linear = nn.Linear(features, width)
        self.omega = 15 if first else 30
        radius = 1 / features if first else math.sqrt(6 / features) / self.omega
        nn.init.uniform_(self.linear.weight, -radius, radius)

    def forward(self, x):
        return torch.sin(self.omega * self.linear(x))


def build():
    return nn.Sequential(Sine(2, 48, first=True), Sine(48, 48), nn.Linear(48, 1))


def reconstruct(frame):
    """Fit sinusoidal hidden layers to one measured voltage frame."""
    return fit_field(frame, build, lr=0.001)
