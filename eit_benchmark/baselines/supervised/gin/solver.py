from ..training import train_and_predict
from .model import GIN


def reconstruct(frame):
    """Graph isomorphism network on neighboring tank pixels."""

    def build(data):
        return GIN(data.grid["inside"]), data.features

    return train_and_predict(frame, build)
