import torch
from torch import nn
from torch.nn import functional as F


def _stage(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


class SpatialAttention(nn.Module):
    """Single-head dot-product attention on two spatial feature maps."""

    def __init__(self, query_channels, context_channels):
        super().__init__()
        self.query = nn.Conv2d(query_channels, 8, 1)
        self.key = nn.Conv2d(context_channels, 8, 1)
        self.value = nn.Conv2d(context_channels, query_channels, 1)

    def forward(self, x, context):
        query = self.query(x).flatten(2)
        key = self.key(context).flatten(2)
        value = self.value(context).flatten(2)
        weights = torch.softmax(key.transpose(1, 2) @ query / 8**0.5, dim=1)
        return (value @ weights).reshape_as(x)


class CrossScale(nn.Module):
    """Fine-scale queries attend to coarse feature keys and values."""

    def __init__(self, coarse, fine):
        super().__init__()
        self.attention = SpatialAttention(fine, coarse)
        self.merge = _stage(2 * fine, fine)

    def forward(self, skip, coarse):
        update = self.attention(skip, coarse)
        return self.merge(torch.cat([skip, update], 1))


class UTransformer(nn.Module):
    """Attention at the bottleneck and across the two coarsest skip connections."""

    def __init__(self):
        super().__init__()
        self.start = _stage(3, 8)
        self.down1 = _stage(8, 16, 2)
        self.down2 = _stage(16, 32, 2)
        self.down3 = _stage(32, 64, 2)
        self.attention = SpatialAttention(64, 64)
        self.up2 = CrossScale(64, 32)
        self.up1 = CrossScale(32, 16)
        self.output = nn.Sequential(_stage(24, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        high = self.start(x)
        middle = self.down1(high)
        low = self.down2(middle)
        coarse = self.down3(low)
        state = coarse + self.attention(coarse, coarse)
        state = self.up1(middle, self.up2(low, state))
        state = F.interpolate(state, scale_factor=2, mode="bilinear", align_corners=False)
        return self.output(torch.cat((high, state), dim=1))
