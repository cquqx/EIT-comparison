import numpy as np

from eit_benchmark.common.linear import _linear, _norm_squared


def reconstruct(frame):
    """Early-stopped Landweber iteration in the linearized voltage model."""

    def iterate(A, b):
        x = np.zeros(A.shape[1])
        step = 1.5 / _norm_squared(A)
        for _ in range(140):
            x += step * (A.T @ (b - A @ x))
        return x

    return _linear(frame, iterate)
