"""Voltage-only coordinate networks for per-frame EIT."""

import math

import numpy as np
import torch
from torch import nn

from eit_benchmark.common.nodal import NodalProblem


def fit_field(frame, build, lr=0.004):
    # The sparse forward and adjoint solves use SciPy on the CPU.
    problem = NodalProblem(frame, torch.device("cpu"))
    bg, low, high = frame["bg"], frame["floor"], frame["ceil"]
    delta = np.linalg.norm(frame["V"] - frame["Vref"])
    if delta == 0:
        return problem.result(torch.full_like(problem.coords[:, 0], bg))
    if not low < bg < high:
        raise ValueError("The background must lie inside the conductivity bounds")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        net = build().double()
        nn.init.normal_(net[-1].weight, std=0.002)
        nn.init.constant_(net[-1].bias, math.log((bg - low) / (high - bg)))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    best_loss = math.inf
    for _ in range(250):
        optimizer.zero_grad(set_to_none=True)
        sigma = low + (high - low) * torch.sigmoid(net(problem.coords).flatten())
        error = problem.residual(sigma) / delta
        loss = error.square().sum() + 0.002 * problem.tv(sigma) / (frame["R"] * bg)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite coordinate network loss")
        if loss.item() < best_loss:
            best_loss = loss.item()
            best = sigma.detach()
        loss.backward()
        optimizer.step()
    return problem.result(best)
