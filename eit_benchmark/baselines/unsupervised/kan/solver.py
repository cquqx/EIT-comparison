import torch
from torch import nn

from ..coordinate import fit_field


class SplineLayer(nn.Module):
    """Add a learnable spline and a SiLU term on each edge of a KAN."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.base = nn.Linear(inputs, outputs)
        self.spline = nn.Linear(inputs * 11, outputs, bias=False)
        self.register_buffer("knots", torch.arange(-7, 8) / 4)

    def forward(self, x):
        t = self.knots
        values = x.unsqueeze(-1)
        basis = ((values >= t[:-1]) & (values < t[1:])).to(x.dtype)
        for order in range(1, 4):
            left = (values - t[: -order - 1]) * basis[..., :-1]
            right = (t[order + 1 :] - values) * basis[..., 1:]
            basis = (left + right) * (4 / order)
        return self.base(torch.nn.functional.silu(x)) + self.spline(basis.flatten(1))


def build():
    return nn.Sequential(SplineLayer(2, 16), nn.Tanh(), SplineLayer(16, 16), nn.Linear(16, 1))


def reconstruct(frame):
    """Fit a coordinate network with cubic B-spline edge functions."""
    return fit_field(frame, build)
