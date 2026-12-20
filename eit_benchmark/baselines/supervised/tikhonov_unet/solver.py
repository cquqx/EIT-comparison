from ..training import train_and_predict
from ..unet import UNet


def reconstruct(frame):
    """Postprocess a regularized pixel reconstruction."""

    def build(data):
        return UNet(), data.project

    return train_and_predict(frame, build)
