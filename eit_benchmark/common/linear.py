"""Classical difference EIT solvers. See SOURCES.md for the upstream algorithms."""

import numpy as np
from scipy.linalg import eigh, solve

from eit_benchmark.common import CEM, field, reading_mask


def measurement_mask(frame):
    mask = reading_mask(frame["C"], frame["M"], "nodrive")
    if not mask.any():
        raise ValueError("Expected measurements away from the drive electrodes")
    return mask


def _problem(frame):
    cem = CEM(frame["nodes"], frame["tri"], frame["el"], frame["z"], frame["C"], frame["M"])
    mask = measurement_mask(frame)
    data = (frame["V"] - frame["Vref"]).ravel()[mask]
    sigma = np.full(len(cem.tri), float(frame["bg"]))
    return cem, mask, data, sigma


def _result(frame, change):
    sigma = np.clip(frame["bg"] + change, frame["floor"], frame["ceil"])
    return field(frame["nodes"], frame["tri"], sigma)


def _norm_squared(A):
    gram = A @ A.T
    last = len(gram) - 1
    value = eigh(gram, eigvals_only=True, subset_by_index=[last, last])[0]
    if value <= 0:
        raise ValueError("Zero sensitivity for this measurement protocol")
    return value


def ridge(A, b, damping):
    """Solve in measurement space. b can contain several right-hand sides."""
    gram = A @ A.T
    gram.flat[:: len(gram) + 1] += damping
    return A.T @ solve(gram, b, assume_a="pos")


def _linear(frame, solver):
    cem, mask, data, sigma = _problem(frame)
    _, J = cem.jacobian(sigma)
    return _result(frame, solver(J[mask], data))
