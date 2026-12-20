"""Compact networks adapted from eit_fenicsx and eit-transformer.

See SOURCES.md and THIRD_PARTY_NOTICES.txt for provenance and license terms.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
        nn.GroupNorm(16, outputs),
        nn.LeakyReLU(0.2, inplace=True),
    )


class Up(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.skip = nn.Sequential(nn.Conv2d(outputs, 4, 1), nn.GroupNorm(1, 4), nn.LeakyReLU(0.2))
        self.merge = nn.Sequential(
            nn.GroupNorm(1, inputs + 4), _conv(inputs + 4, outputs), _conv(outputs, outputs)
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.merge(torch.cat((x, self.skip(skip)), dim=1))


class UNet(nn.Module):
    """Three resolution levels and compressed skip connections."""

    def __init__(self):
        super().__init__()
        self.start = _conv(1, 16)
        self.down1 = nn.Sequential(_conv(16, 32, 2), _conv(32, 32))
        self.down2 = nn.Sequential(_conv(32, 32, 2), _conv(32, 32))
        self.up1 = Up(32, 32)
        self.up2 = Up(32, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        first = self.start(x)
        second = self.down1(first)
        bottom = self.down2(second)
        return self.output(self.up2(self.up1(bottom, second), first))
