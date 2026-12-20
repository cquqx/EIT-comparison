import torch

from ..training import identity, train_and_predict
from .model import LearnedIterative


def reconstruct(frame):
    """Alternate linearized data consistency and learned image corrections."""

    def build(data):
        model = LearnedIterative(
            torch.from_numpy(data.forward).float(), torch.from_numpy(data.inverse).float()
        )
        return model, identity

    return train_and_predict(frame, build)
