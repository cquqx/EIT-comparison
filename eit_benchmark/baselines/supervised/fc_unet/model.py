import torch
from torch import nn

from ..unet import UNet


class FCUNet(nn.Module):
    """Learn both the voltage-to-image map and the U-Net decoder."""

    def __init__(self, initial):
        super().__init__()
        self.lift = nn.Linear(initial.shape[1], initial.shape[0], bias=False)
        with torch.no_grad():
            self.lift.weight.copy_(initial)
        self.decoder = UNet()

    def forward(self, y):
        return self.decoder(self.lift(y).view(len(y), 1, 32, 32))
