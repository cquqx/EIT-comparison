"""Shared training and validation on synthetic EIT pairs for one acquisition."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from eit_benchmark.common import pixels
from eit_benchmark.common.linear import _norm_squared, measurement_mask, ridge
from eit_benchmark.common.pixel import pixel_model

N_TRAIN = 384
N_VALID = 64


def _phantoms(grid, bg, low, high, rng):
    """Sample relative conductivity contrasts independently of the input voltages."""
    x, y = (grid["centres"] - (grid["hi"] + grid["lo"]) / 2).T
    radius = max(grid["hi"] - grid["lo"]) / 2
    x, y = x / radius, y / radius
    labels = np.zeros((N_TRAIN + N_VALID, len(x)))
    for image in labels:
        for _ in range(rng.integers(1, 4)):
            a, b = rng.uniform(0.10, 0.33, 2)
            r = np.sqrt(rng.uniform()) * (1 - max(a, b))
            angle, rotation = rng.uniform(0, 2 * np.pi, 2)
            dx, dy = x - r * np.cos(angle), y - r * np.sin(angle)
            u = (dx * np.cos(rotation) - dy * np.sin(rotation)) / a
            v = (dy * np.cos(rotation) + dx * np.sin(rotation)) / b
            if rng.uniform() < 0.5:
                inside = u**2 + v**2 < 1
            else:
                inside = np.maximum(np.abs(u), np.abs(v)) < 1
            sign = rng.choice([-1, 1])
            image[inside] = sign * rng.uniform(0.15, 0.95)
    return np.clip(labels, low / bg - 1, high / bg - 1)


def _pairs(frame, mask):
    """Build the training and validation sets without using the target frame."""
    rng = np.random.default_rng(2026)
    J, grid, bg, _ = pixel_model(frame, mask, 32, int(len(frame["nodes"]) <= 4000))
    labels = _phantoms(grid, bg, frame["floor"], frame["ceil"], rng)
    # Normalize channels by the training set alone, before pixel inversion.
    A = bg * J
    voltage = labels @ A.T
    scale = np.sqrt(np.mean(voltage[:N_TRAIN] ** 2, axis=0))
    if scale.max() == 0:
        raise ValueError("Zero voltage response for the simulated training scenes")
    scale = np.maximum(scale, scale.max() * 1e-4)
    voltage = voltage / scale + rng.normal(0, 0.01, voltage.shape)
    forward = np.zeros((len(scale), 32**2))
    forward[:, grid["inside"]] = A / scale[:, None]
    return grid, bg, scale, forward, voltage, labels


@dataclass
class TrainingData:
    """Training inputs and shared transforms, separate from the measured voltage."""

    grid: dict
    forward: np.ndarray
    voltage: np.ndarray
    labels: np.ndarray
    scale: np.ndarray
    mask: np.ndarray

    @cached_property
    def inverse(self):
        damping = 0.002 * _norm_squared(self.forward)
        return ridge(self.forward, np.eye(len(self.forward)), damping)

    def project(self, y):
        return (y @ self.inverse.T).reshape(-1, 1, 32, 32)

    def features(self, y):
        grid = self.grid
        coords = np.stack([grid["X"], grid["Y"]])
        coords = (coords - coords.mean(axis=(1, 2), keepdims=True)) / (
            max(grid["hi"] - grid["lo"]) / 2
        )
        return np.concatenate(
            (self.project(y), np.broadcast_to(coords, (len(y), *coords.shape))), axis=1
        )


def identity(voltage):
    return voltage


def _train(model, inputs, targets, inside):
    """Select the lowest validation MSE over a fixed training schedule."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_score = np.inf
    generator = torch.Generator().manual_seed(2026)
    for _ in range(12):
        model.train()
        for batch in torch.randperm(N_TRAIN, generator=generator).split(32):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs[batch]).flatten(1)[:, inside]
            loss = (prediction - targets[batch]).square().mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(inputs[N_TRAIN:]).flatten(1)[:, inside]
            score = (pred - targets[N_TRAIN:]).square().mean().item()
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite supervised validation error")
        if score < best_score:
            best_score = score
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)


def train_and_predict(frame, build):
    mask = measurement_mask(frame)
    grid, bg, scale, forward, voltage, labels = _pairs(frame, mask)
    observed = (frame["V"] - frame["Vref"]).ravel()[mask]
    if not np.any(observed):
        return pixels(grid, np.full(len(grid["centres"]), bg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        data = TrainingData(grid, forward, voltage, labels, scale, mask)
        model, transform = build(data)
    model.to(device)
    inside = torch.as_tensor(grid["inside"], device=device)
    inputs = torch.as_tensor(transform(voltage), dtype=torch.float32, device=device)
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device)
    _train(model, inputs, targets, inside)
    model.eval()
    with torch.inference_mode():
        test_input = transform((observed / scale)[None])
        target = torch.as_tensor(test_input, dtype=torch.float32, device=device)
        change = model(target).flatten()[inside].cpu().numpy()
    sigma = np.clip(bg * (1.0 + change), frame["floor"], frame["ceil"])
    return pixels(grid, sigma)
