import numpy as np

from ..training import N_TRAIN, identity, train_and_predict
from .model import PODDeepONet


def _pod_basis(grid, labels):
    """Compute a spatial basis exclusively from the training conductivity images."""
    train = labels[:N_TRAIN]
    mean = np.zeros(32**2)
    mean[grid["inside"]] = train.mean(0)
    _, _, modes = np.linalg.svd(train - train.mean(0), full_matrices=False)
    basis = np.zeros((48, 32**2))
    basis[:, grid["inside"]] = modes[:48]
    return basis, mean


def reconstruct(frame):
    """Voltage branch and an image basis learned by proper orthogonal decomposition."""

    def build(data):
        return PODDeepONet(data.voltage.shape[1], *_pod_basis(data.grid, data.labels)), identity

    return train_and_predict(frame, build)
