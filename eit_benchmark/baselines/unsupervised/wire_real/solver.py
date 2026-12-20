import torch
from torch import nn

from ..coordinate import fit_field


class RealGabor(nn.Module):
    def __init__(self, features, width, first=False):
        super().__init__()
        self.frequency = nn.Linear(features, width)
        self.envelope = nn.Linear(features, width)
        self.omega = 12 if first else 5

    def forward(self, x):
        carrier = torch.cos(self.omega * self.frequency(x))
        return carrier * torch.exp(-(3 * self.envelope(x)).square())


def build():
    return nn.Sequential(RealGabor(2, 48, first=True), RealGabor(48, 48), nn.Linear(48, 1))


def reconstruct(frame):
    """Fit real Gabor wavelet layers to one measured voltage frame."""
    return fit_field(frame, build)
