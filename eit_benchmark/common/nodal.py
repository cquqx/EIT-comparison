"""Differentiable electrode readings and piecewise linear mesh gradients."""
import numpy as np
import torch

from eit_benchmark.common import absolute, field


class CEMReadings(torch.autograd.Function):
    """torch wrapper: element conductivity (tensor) -> readings (float64 tensor), gradient by the adjoint."""

    @staticmethod
    def forward(ctx, sigma_e, cem):
        f, x, U = cem.solve(sigma_e.detach().cpu().double().numpy())
        ctx.cem, ctx.f, ctx.x, ctx.dev, ctx.dt = cem, f, x, sigma_e.device, sigma_e.dtype
        return torch.tensor(U, dtype=torch.float64, device=sigma_e.device)

    @staticmethod
    def backward(ctx, gU):
        g = ctx.cem.vjp(ctx.f, ctx.x, gU.detach().cpu().double().numpy())
        return torch.tensor(g, dtype=ctx.dt, device=ctx.dev), None


def fem_ops(nodes: np.ndarray, triangles: np.ndarray):
    p = torch.as_tensor(nodes[triangles], dtype=torch.float64)
    twice = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (
        p[:, 1, 1] - p[:, 0, 1]
    )
    grads = (
        torch.stack(
            (
                torch.stack((p[:, 1, 1] - p[:, 2, 1], p[:, 2, 0] - p[:, 1, 0]), dim=1),
                torch.stack((p[:, 2, 1] - p[:, 0, 1], p[:, 0, 0] - p[:, 2, 0]), dim=1),
                torch.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 1, 0] - p[:, 0, 0]), dim=1),
            ),
            dim=1,
        )
        / twice[:, None, None]
    )
    return grads, twice * 0.5


class NodalProblem:
    def __init__(self, frame, device):
        self.frame = frame
        self.cem, voltage, self.blank = absolute(frame)
        self.target = torch.as_tensor(voltage, dtype=torch.float64, device=device)
        self.tri = torch.as_tensor(frame["tri"], dtype=torch.long, device=device)
        self.coords = torch.as_tensor(frame["unit"], dtype=torch.float64, device=device)
        grads, area = fem_ops(frame["nodes"], frame["tri"])
        self.gradients = grads.to(device)
        self.areas = area.to(device)

    def residual(self, sigma):
        elements = sigma[self.tri].mean(1)
        return CEMReadings.apply(elements, self.cem) - self.target

    def gradient(self, sigma):
        return torch.einsum("tji,tj->ti", self.gradients, sigma[self.tri])

    def tv(self, sigma, beta=1e-8):
        grad = self.gradient(sigma)
        return (self.areas * (grad.square().sum(1) + beta).sqrt()).sum()

    def result(self, sigma):
        return field(self.frame["nodes"], self.frame["tri"], sigma.detach().cpu().numpy())
