from ..training import identity, train_and_predict
from .model import ResMLP


def reconstruct(frame):
    """Residual MLP from voltage channels to pixels."""

    def build(data):
        return ResMLP(data.voltage.shape[1]), identity

    return train_and_predict(frame, build)
