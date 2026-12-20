from torch import nn


class ResMLP(nn.Module):
    """Dense residual voltage-to-image regressor."""

    def __init__(self, channels, width=192):
        super().__init__()
        self.lift = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(4)
        )
        self.readout = nn.Linear(width, 32**2)

    def forward(self, voltage):
        h = self.lift(voltage)
        for block in self.blocks:
            h = h + block(h)
        return self.readout(h).reshape(-1, 1, 32, 32)
