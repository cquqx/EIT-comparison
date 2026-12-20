import numpy as np

from eit_benchmark.baselines.regularization.d_bar.solver import DBar

from ..training import train_and_predict
from .model import ResidualDBar


def _dbar_transform(frame, mask, grid, scale):
    solver = DBar(frame, mask, grid["centres"])

    def scatter(y):
        images = np.zeros((len(y), 32**2))
        images[:, grid["inside"]] = solver.images(y * scale)
        return images.reshape(-1, 1, 32, 32)

    return scatter


def reconstruct(frame):
    """Residual U-Net correction of D-bar reconstructions."""

    def build(data):
        return ResidualDBar(), _dbar_transform(frame, data.mask, data.grid, data.scale)

    return train_and_predict(frame, build)
