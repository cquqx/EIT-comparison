"""Fourier feature prior on the inverse mesh."""
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch import nn

from eit_benchmark.common.nodal import NodalProblem

SEED = 20260928
FOURIER_ROWS = 128
FOURIER_STD = 1.0
ETA = 2.0


class FourierMLP(nn.Module):
    def __init__(self, coords: torch.Tensor, sigma_hom: float):
        super().__init__()
        self.sigma_hom = float(sigma_hom)
        generator = torch.Generator(device=coords.device).manual_seed(SEED)
        b = (
            torch.randn(
                (FOURIER_ROWS, 2), generator=generator, dtype=coords.dtype, device=coords.device
            )
            * FOURIER_STD
        )
        self.register_buffer("B", b)
        self.net = nn.Sequential(
            nn.Linear(2 * FOURIER_ROWS, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        ).to(dtype=coords.dtype)
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        projected = 2.0 * torch.pi * coords @ self.B.T
        features = torch.cat((torch.sin(projected), torch.cos(projected)), dim=1)
        return ETA * self.sigma_hom * torch.sigmoid(self.net(features)).squeeze(1)


def reconstruct(frame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = NodalProblem(frame, device)
    torch.manual_seed(SEED + 1)
    target = p.target.cpu().numpy()

    def objective(value):
        return np.mean((p.cem.predict(np.full(len(frame["tri"]), value)) - target) ** 2)

    hom = minimize_scalar(
        objective,
        bounds=(frame["floor"], frame["ceil"]),
        method="bounded",
        options={"xatol": 1e-5},
    )
    model = FourierMLP(p.coords, hom.x).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    best_loss = float("inf")
    for step in range(3000):
        optimizer.zero_grad(set_to_none=True)
        sigma = model(p.coords)
        loss = 0.5 * p.residual(sigma).square().sum() + 0.001 * p.tv(sigma, 1e-4)
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite FFP objective")
        if value < best_loss:
            best_loss, best = value, sigma.detach().clone()
        loss.backward()
        optimizer.step()
    return p.result(best)
