"""Align adjacent electrode pairs and simulate unlabeled training voltages."""
import numpy as np
from matplotlib.path import Path as Polygon

from .refine import image_grid, interpolate_elements


def signed_rows(wanted, available):
    equal = np.isclose(wanted[:, None, :], available[None, :, :]).all(axis=-1)
    opposite = np.isclose(wanted[:, None, :], -available[None, :, :]).all(axis=-1)
    matches = equal | opposite
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("An adjacent electrode pair has no unique recorded row")
    rows = matches.argmax(axis=1)
    sign = np.where(equal[np.arange(len(rows)), rows], 1, -1)
    return rows, sign


def make_scene(points, rng, background, floor):
    conductivity = np.full(len(points), background)
    count = rng.choice([1, 2, 3], p=[0.20, 0.65, 0.15])
    objects = []
    for _ in range(count):
        for _ in range(200):
            radius = rng.uniform(0.12, 0.49)
            center = rng.uniform(-0.83, 0.83, 2)
            separated = all(
                np.linalg.norm(center - other) > radius + size + 0.025 for other, size in objects
            )
            if np.linalg.norm(center) + radius < 0.92 and separated:
                break
        else:
            raise RuntimeError("Unable to place a separated target")
        objects.append((center, radius))
        shape = rng.choice(["ellipse", "triangle", "quad", "pentagon"], p=[0.34, 0.24, 0.30, 0.12])
        angle = rng.uniform(0, 2 * np.pi)
        if shape == "ellipse":
            c, s = np.cos(angle), np.sin(angle)
            xy = (points - center) @ np.array([[c, -s], [s, c]])
            inside = (
                (xy[:, 0] / radius) ** 2 + (xy[:, 1] / (radius * rng.uniform(0.65, 1))) ** 2
            ) < 1
        else:
            sides = {"triangle": 3, "quad": 4, "pentagon": 5}[shape]
            angles = angle + np.arange(sides) * 2 * np.pi / sides
            directions = np.column_stack([np.cos(angles), np.sin(angles)])
            vertices = center + directions * (radius * rng.uniform(0.80, 1.0, (sides, 1)))
            inside = Polygon(vertices).contains_points(points)
        ratio = (
            rng.uniform(floor / background, 0.10)
            if rng.random() < 0.55
            else rng.uniform(0.10, 0.70)
        )
        conductivity[inside] = background * ratio
    return conductivity


def normalize(j):
    row_sum = j.sum(axis=1)
    if np.any(abs(row_sum) < 1e-10 * np.linalg.norm(j, axis=1)):
        raise ValueError("A sensitivity row has a vanishing sum")
    return j / row_sum[:, None], row_sum


def measurements(frame):
    centers = frame["unit"][frame["el"]].mean(axis=(1, 2))
    phase = np.arctan2(centers[:, 1], centers[:, 0])
    order = np.argsort(np.round(np.mod(phase + np.pi / 16, 2 * np.pi), 10))
    adjacent = np.eye(16)[order] - np.eye(16)[np.roll(order, -1)]
    drive, sign_c = signed_rows(adjacent, frame["C"])
    measure, sign_m = signed_rows(adjacent, frame["M"])
    difference = (frame["V"] - frame["Vref"])[np.ix_(drive, measure)]
    return adjacent, difference * sign_c[:, None] * sign_m


def training_data(problem):
    xy = image_grid(32)
    mask = np.linalg.norm(xy, axis=-1) < 1
    interpolation = interpolate_elements(problem.centers, xy, mask)
    sigma = np.full(len(problem.tri), problem.bg)
    base, J = problem.cem.predict_jacobian(sigma)
    jac = J[problem.drive, problem.measure].reshape(208, -1) @ interpolation
    # The network flattens the entire image, including pixels outside the tank.
    inside, row_sum = normalize(jac)
    A = np.zeros((len(row_sum), mask.size), dtype=np.float32)
    A[:, mask.ravel()] = inside
    rng = np.random.default_rng(20261201)
    raw = np.empty((1536 + 192, 208), dtype=np.float32)
    for row in raw:
        scene = make_scene(problem.centers, rng, problem.bg, problem.floor)
        row[:] = problem.select(problem.cem.predict(scene) - base) / row_sum
    return raw, A, row_sum, mask
