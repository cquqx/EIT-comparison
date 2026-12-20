import numpy as np

from eit_benchmark.common import field
from eit_benchmark.common.linear import _norm_squared, _problem, ridge


def reconstruct(frame):
    """Damped nonlinear inversion with backtracking and conductivity bounds."""
    cem, mask, data, sigma = _problem(frame)
    target = cem.predict(sigma).ravel()[mask] + data
    for step in range(6):
        prediction, J = cem.jacobian(sigma)
        residual = target - prediction.ravel()[mask]
        if np.linalg.norm(residual) <= 1e-4 * np.linalg.norm(data):
            break
        A = J[mask]
        damping = max(1e-5, 0.002 * 0.3**step) * _norm_squared(A)
        update = ridge(A, residual, damping)
        for fraction in (1.0, 0.5, 0.25, 0.125):
            candidate = np.clip(sigma + fraction * update, frame["floor"], frame["ceil"])
            error = target - cem.predict(candidate).ravel()[mask]
            if error @ error < residual @ residual:
                sigma = candidate
                break
        else:
            break
    return field(cem.nodes, cem.tri, sigma)
