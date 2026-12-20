import torch
from torch import nn


class PODDeepONet(nn.Module):
    """Project learned voltage coefficients onto empirical spatial modes."""

    def __init__(self, channels, basis, mean):
        super().__init__()
        self.register_buffer("basis", torch.as_tensor(basis, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.branch = nn.Sequential(
            nn.Linear(channels, 192),
            nn.GELU(),
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Linear(128, len(basis)),
        )

    def forward(self, voltage):
        image = self.mean + self.branch(voltage) @ self.basis
        return image.reshape(-1, 1, 32, 32)
