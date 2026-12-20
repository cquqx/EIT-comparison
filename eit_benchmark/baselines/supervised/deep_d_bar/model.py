import torch
from torch import nn


class ResidualDBar(nn.Module):
    """Refine a D-bar contrast estimate with a two-resolution residual U-Net."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU()
        )
        self.coarse = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        )
        self.correction = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1)
        )

    def forward(self, x):
        fine = self.fine(x)
        return x + self.correction(torch.cat([fine, self.coarse(fine)], dim=1))
