import numpy as np

from eit_benchmark.common.linear import _linear


def reconstruct(frame):
    """Conjugate gradients for least squares with early stopping."""

    def iterate(A, b):
        x = np.zeros(A.shape[1])
        residual = b.copy()
        direction = A.T @ residual
        power = direction @ direction
        threshold = 1e-14 * power
        for _ in range(15):
            if power <= threshold:
                break
            image = A @ direction
            alpha = power / (image @ image)
            x += alpha * direction
            residual -= alpha * image
            gradient = A.T @ residual
            new_power = gradient @ gradient
            direction = gradient + (new_power / power) * direction
            power = new_power
        return x

    return _linear(frame, iterate)
