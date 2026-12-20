"""Project the element Jacobian onto interior pixels."""

import numpy as np
from scipy.spatial.distance import cdist

from . import CEM, best_homogeneous, element_to_pixel, pixel_grid, pixels, red_refine
from .linear import measurement_mask


def pixel_model(D, mask, width, refine):
    """Jpixel = dU/dsigma summed over the elements whose centroid lies in each pixel (width x width grid, pixels inside
    the domain), at the best homogeneous sigma_0 for V_ref; Jacobian mesh = inverse mesh refined `refine` times.
    """
    nodes, tri, el = D["nodes"], D["tri"], D["el"]
    for _ in range(refine):
        nodes, tri, el = red_refine(nodes, tri, el)
    cem = CEM(nodes, tri, el, D["z"], D["C"], D["M"])
    s0 = D.get("background") or best_homogeneous(cem, D["Vref"], len(tri))
    _, J = cem.jacobian(np.full(len(tri), s0))
    grid = pixel_grid(D["nodes"], D["tri"], width)
    P = element_to_pixel(grid, nodes, tri)
    return np.asarray((P.T @ J[mask].T).T), grid, float(s0), (len(nodes), len(tri))


def spatial_reconstruction(frame, estimator):
    mask = measurement_mask(frame)
    J, grid, bg, _ = pixel_model(frame, mask, 32, int(len(frame["nodes"]) <= 4000))
    data = (frame["V"] - frame["Vref"]).ravel()[mask]
    positions = grid["centres"] / frame["R"]
    distances = cdist(positions, positions, "sqeuclidean")
    change = estimator(J, data, distances)
    return pixels(grid, np.clip(bg + change, frame["floor"], frame["ceil"]))
