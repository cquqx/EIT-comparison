import torch
from torch import nn

from ..coordinate import fit_field


class GaborFilters(nn.Module):
    """Multiply learned features by spatially localized coordinate filters."""

    def __init__(self, width=48):
        super().__init__()
        self.centres = nn.Parameter(torch.empty(3, width, 2).uniform_(-1, 1))
        self.log_precision = nn.Parameter(torch.ones(3, width))
        self.waves = nn.ModuleList(nn.Linear(2, width) for _ in range(3))
        self.mix = nn.ModuleList(nn.Linear(width, width) for _ in range(2))

    def _filter(self, x, i):
        d2 = (x[:, None, :] - self.centres[i]).square().sum(-1)
        window = torch.exp(-0.5 * self.log_precision[i].exp() * d2)
        return window * torch.sin(8 * self.waves[i](x))

    def forward(self, x):
        h = self._filter(x, 0)
        for i, linear in enumerate(self.mix, start=1):
            h = linear(h) * self._filter(x, i)
        return h


def build():
    return nn.Sequential(GaborFilters(), nn.Linear(48, 1))


def reconstruct(frame):
    """Fit a multiplicative filter network to electrode voltages."""
    return fit_field(frame, build)
