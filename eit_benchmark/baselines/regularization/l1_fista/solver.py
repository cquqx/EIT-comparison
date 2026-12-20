import numpy as np

from eit_benchmark.common.linear import _linear, _norm_squared


def reconstruct(frame):
    """Sparse contrast reconstruction in sensitivity-normalized coordinates."""

    def iterate(A, b):
        norms = np.linalg.norm(A, axis=0)
        weights = np.maximum(norms, max(1e-30, 1e-4 * norms.max()))
        B = A / weights
        step = 1 / _norm_squared(B)
        threshold = 0.01 * np.max(np.abs(B.T @ b)) * step
        x = y = np.zeros(B.shape[1])
        t = 1.0
        for _ in range(120):
            z = y + step * (B.T @ (b - B @ y))
            new = np.sign(z) * np.maximum(np.abs(z) - threshold, 0)
            t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = new + ((t - 1) / t_next) * (new - x)
            x, t = new, t_next
        return x / weights

    return _linear(frame, iterate)
