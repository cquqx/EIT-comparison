import numpy as np

from ..training import train_and_predict
from .model import UTransformer


def reconstruct(frame):
    """Multiscale attention with image gradients and skip connections."""

    def build(data):
        def with_gradients(y):
            image = data.project(y)
            return np.concatenate([image, *np.gradient(image, axis=(2, 3))], axis=1)

        return UTransformer(), with_gradients

    return train_and_predict(frame, build)
