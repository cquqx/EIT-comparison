from ..training import train_and_predict
from .model import fourier_model


def reconstruct(frame):
    """Predict contrast with a Fourier neural operator on a projected image and coordinates."""

    def build(data):
        return fourier_model(), data.features

    return train_and_predict(frame, build)
