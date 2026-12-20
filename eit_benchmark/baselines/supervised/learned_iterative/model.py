import torch
from torch import nn


class LearnedIterative(nn.Module):
    """Unroll three image updates with a new voltage residual at each step."""

    def __init__(self, forward_matrix, inverse):
        super().__init__()
        self.register_buffer("matrix", forward_matrix)
        self.register_buffer("inverse", inverse)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(16, 16, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(16, 1, 3, padding=1),
            )
            for _ in range(3)
        )

    def forward(self, y):
        x = y.new_zeros(len(y), 1, 32, 32)
        for block in self.blocks:
            residual = y - x.flatten(1) @ self.matrix.T
            update = (residual @ self.inverse.T).view_as(x)
            x = x + update + block(torch.cat((x, update), dim=1))
        return x
