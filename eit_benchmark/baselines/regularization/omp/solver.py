import numpy as np

from eit_benchmark.common.pixel import spatial_reconstruction


def _pursuit(J, data, distances):
    # Each atom describes a single inclusion at one of three spatial scales.
    dictionary = np.hstack([distances < r**2 for r in (0.10, 0.18, 0.28)])
    response = J @ dictionary
    norm = np.linalg.norm(response, axis=0)
    atoms = np.divide(response, norm, out=np.zeros_like(response), where=norm > 0)
    residual = data.copy()
    selected = []
    image = np.zeros(J.shape[1])
    for _ in range(8):
        scores = np.abs(atoms.T @ residual)
        scores[selected] = 0
        index = np.argmax(scores)
        if scores[index] <= 1e-10 * np.linalg.norm(data):
            break
        selected.append(index)
        basis = response[:, selected]
        coefficients = np.linalg.lstsq(basis, data, rcond=1e-6)[0]
        residual = data - basis @ coefficients
        image = dictionary[:, selected] @ coefficients
        if np.linalg.norm(residual) < 0.05 * np.linalg.norm(data):
            break
    return image


def reconstruct(frame):
    """Greedily select inclusion locations and refit their contrasts jointly."""
    return spatial_reconstruction(frame, _pursuit)
