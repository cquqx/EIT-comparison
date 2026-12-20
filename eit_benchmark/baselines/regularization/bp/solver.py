import numpy as np

from eit_benchmark.common.linear import _problem, _result


def reconstruct(frame):
    """Equipotential-band backprojection with a fitted conductivity scale."""
    cem, mask, data, sigma = _problem(frame)
    M = frame["M"]
    if not (np.all((abs(M) > 1e-12).sum(axis=1) == 2) and np.allclose(M.sum(1), 0)):
        raise ValueError("BP requires bipolar voltage measurements")
    _, solution, blank = cem.solve(sigma)
    reduced = solution[cem.n :]
    potentials = np.vstack((reduced.sum(0), -reduced))
    drive, pair = np.nonzero(mask.reshape(blank.shape))
    left = potentials[M.argmax(1)[pair], drive]
    right = potentials[M.argmin(1)[pair], drive]
    u = solution[: cem.n, drive]
    bands = (u > np.minimum(left, right)) & (u <= np.maximum(left, right))
    raw = bands @ (-np.sign(blank.ravel()[mask]) * data)
    _, J = cem.jacobian(sigma)
    response = J[mask] @ raw[cem.tri].mean(1)
    power = response @ response
    gain = max(0.0, (response @ data) / power) if power > 0 else 0.0
    return _result(frame, raw * gain)
