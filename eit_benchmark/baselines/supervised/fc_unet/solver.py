import numpy as np
import torch

from eit_benchmark.common.linear import ridge

from ..training import N_TRAIN, identity, train_and_predict
from .model import FCUNet


def reconstruct(frame):
    """Map voltage channels directly to a trainable spatial representation."""

    def build(data):
        X = data.voltage[:N_TRAIN]
        initial = np.zeros((32**2, X.shape[1]))
        initial[data.grid["inside"]] = ridge(X, data.labels[:N_TRAIN], 0.1 * len(X)).T
        return FCUNet(torch.from_numpy(initial).float()), identity

    return train_and_predict(frame, build)
