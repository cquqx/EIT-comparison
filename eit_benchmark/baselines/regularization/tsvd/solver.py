from scipy.linalg import eigh

from eit_benchmark.common.linear import _linear


def reconstruct(frame):
    """Truncate singular values below 2% of the largest singular value."""

    def solve_truncated(A, b):
        values, U = eigh(A @ A.T)
        keep = values > max(0.0, 0.02**2 * values[-1])
        modes = U[:, keep]
        return A.T @ (modes @ ((modes.T @ b) / values[keep]))

    return _linear(frame, solve_truncated)
