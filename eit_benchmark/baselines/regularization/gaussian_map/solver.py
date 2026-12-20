import numpy as np
from scipy.linalg import solve

from eit_benchmark.common.pixel import spatial_reconstruction


def _gaussian(J, data, distances):
    covariance = np.exp(-distances / (2 * 0.15**2))
    cross = covariance @ J.T
    gram = J @ cross
    gram.flat[:: len(gram) + 1] += 0.005 * gram.trace() / len(gram)
    return cross @ solve(gram, data, assume_a="pos")


def reconstruct(frame):
    """Maximum a posteriori estimate under a squared-exponential field prior."""
    return spatial_reconstruction(frame, _gaussian)
