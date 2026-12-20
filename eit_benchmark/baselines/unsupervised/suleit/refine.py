"""Refinement of the SULEIT prediction on a 64 by 64 grid."""
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit

from eit_benchmark.common.element_cem import ElementCEM


def image_grid(size):
    axis = (np.arange(size) + 0.5) * (2 / size) - 1
    return np.stack(np.meshgrid(axis, -axis), axis=-1)


def interpolate_elements(centers, xy, mask):
    size = len(xy)
    spacing = 2 / size
    # Match the edge conventions of the 32-pixel encoder and 64-pixel refinement.
    eps = 1e-5 if size == 32 else 1e-9
    ij = np.clip((centers * [1, -1] + 1) / spacing - 0.5, 0, size - 1 - eps)
    ix, iy = ij.astype(int).T
    u, v = (ij - ij.astype(int)).T
    cols = np.column_stack(
        [iy * size + ix, iy * size + ix + 1, (iy + 1) * size + ix, (iy + 1) * size + ix + 1]
    )
    weights = np.column_stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v])
    weights *= mask.ravel()[cols]
    missing = weights.sum(axis=1) == 0
    if np.any(missing):
        inside = np.flatnonzero(mask)
        nn = cKDTree(xy[mask]).query(centers[missing])[1]
        cols[missing, 0] = inside[nn]
        weights[missing, 0] = 1
    weights /= weights.sum(axis=1, keepdims=True)
    return sparse.csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(centers)), 4), cols.ravel())),
        shape=(len(centers), size**2),
    )[:, mask.ravel()]


class Problem:
    def __init__(self, frame, adjacent):
        self.xy = image_grid(64)
        self.mask = np.linalg.norm(self.xy, axis=-1) < 1
        self.bg = frame["bg"]
        self.floor = frame["floor"]
        self.contrast = self.bg - self.floor
        self.drive = np.arange(16)[:, None]
        self.measure = (self.drive + np.arange(2, 15)) % 16
        nodes = frame["nodes"]
        self.tri = frame["tri"]
        self.cem = ElementCEM(nodes, self.tri, frame["el"], adjacent, adjacent, frame["z"])
        self.centers = frame["unit"][self.tri].mean(axis=1)
        self.project = interpolate_elements(self.centers, self.xy, self.mask)
        self.blank = self.cem.predict(np.full(len(self.tri), self.bg))

        indices = np.full(self.mask.shape, -1, dtype=int)
        indices[self.mask] = np.arange(self.mask.sum())
        left = np.r_[indices[:, :-1].ravel(), indices[:-1, :].ravel()]
        right = np.r_[indices[:, 1:].ravel(), indices[1:, :].ravel()]
        both = (left >= 0) & (right >= 0)
        left, right = left[both], right[both]
        count = len(left)
        self.edges = sparse.csr_matrix(
            (
                np.tile([1.0, -1.0], count),
                (np.repeat(np.arange(count), 2), np.column_stack([left, right]).ravel()),
            ),
            shape=(count, int(self.mask.sum())),
        )
        left = np.r_[indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()]
        right = np.r_[indices[1:, 1:].ravel(), indices[1:, :-1].ravel()]
        both = (left >= 0) & (right >= 0)
        left, right = left[both], right[both]
        count = len(left)
        diagonals = sparse.csr_matrix(
            (
                np.tile([1.0, -1.0], count),
                (np.repeat(np.arange(count), 2), np.column_stack([left, right]).ravel()),
            ),
            shape=(count, int(self.mask.sum())),
        )
        self.eight_edges = sparse.vstack((self.edges, diagonals), format="csr")
        self.eight_weights = np.r_[
            np.full(self.edges.shape[0], 0.5), np.full(diagonals.shape[0], 0.5 / np.sqrt(2))
        ]

    def to_sigma(self, fraction):
        result = np.full(self.mask.shape, np.nan)
        result[self.mask] = self.bg - self.contrast * fraction
        return result

    def select(self, table):
        return table[self.drive, self.measure].ravel()

    def data_term(self, fraction, target, scale):
        fem = self.cem
        material = self.bg - self.contrast * (self.project @ fraction)
        solver = fem.factor(material)
        solutions = solver.solve(fem.rhs)
        delta = solutions[fem.n :].T @ fem.measure.T - self.blank
        residual = (self.select(delta) - target) / scale
        coefficients = np.zeros_like(delta)
        coefficients[self.drive, self.measure] = (residual / (scale * len(target))).reshape(16, 13)
        adjoint = solver.solve(fem.adjoint_rhs @ coefficients.T)
        product = np.einsum(
            "tip,tij,tjp->t", solutions[self.tri], fem.local_k, adjoint[self.tri], optimize=True
        )
        return 0.5 * np.mean(residual**2), self.contrast * (self.project.T @ product)

    def initial(self, previous_delta):
        source_xy = image_grid(len(previous_delta))
        source_mask = np.linalg.norm(source_xy, axis=-1) < 1
        # Extend the edge pixels so interpolation remains continuous at the disk boundary.
        nearest = cKDTree(source_xy[source_mask]).query(source_xy[~source_mask])[1]
        full = previous_delta.copy()
        full[~source_mask] = full[source_mask][nearest]
        size = len(full)
        center_coordinates = ((self.xy[self.mask] * [1, -1] + 1) * (size / 2) - 0.5).T[::-1]
        initial_delta = map_coordinates(full, center_coordinates, order=1, mode="nearest")
        low = expit((-initial_delta - 0.5 * self.contrast) / 0.16)
        return low


def solve(problem, voltage, initial_delta):
    initial = problem.initial(initial_delta)
    scale = np.sqrt(np.mean(voltage**2))
    edges = problem.eight_edges
    edge_weights = problem.eight_weights
    iterations = 285
    pixels = len(initial)
    spacing = 2 / len(problem.xy)

    def objective(fraction, blend):
        data, grad = problem.data_term(fraction, voltage, scale)
        diffs = edges @ fraction
        tv_denom = np.sqrt(diffs**2 + 0.045**2)
        tv_weight = 2.5e-4 / (pixels * spacing)
        tv = tv_weight * np.sum(edge_weights * (tv_denom - 0.045))
        grad += tv_weight * (edges.T @ (edge_weights * diffs / tv_denom))
        mixed = fraction * (1 - fraction)
        phase_weight = blend * 0.012 / pixels
        phase = phase_weight * np.sum(mixed * mixed)
        grad += 2 * phase_weight * mixed * (1 - 2 * fraction)
        prior_weight = 4e-4 / pixels
        prior = prior_weight * np.sum((fraction - initial) ** 2)
        grad += 2 * prior_weight * (fraction - initial)
        return data + tv + phase + prior, grad

    bounds = [(0.0, 1.0)] * pixels
    fraction = initial
    for stage, (blend, maximum) in enumerate(
        ((0.15, iterations // 3), (1.0, iterations - iterations // 3))
    ):
        fit = minimize(
            objective,
            fraction,
            args=(blend,),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maximum, "ftol": 1e-10, "gtol": 1e-7, "maxcor": 18},
        )
        fraction = fit.x
        if not np.isfinite(fit.fun) or (not fit.success and fit.status != 1):
            raise RuntimeError(f"Refinement stage {stage+1}: {fit.message}")
    return problem.to_sigma(fraction)
