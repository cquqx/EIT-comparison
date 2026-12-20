from eit_benchmark.common.linear import _linear, _norm_squared, ridge


def reconstruct(frame):
    """Zero-order Tikhonov with a relative spectral damping factor."""
    return _linear(frame, lambda A, b: ridge(A, b, 1e-3 * _norm_squared(A)))
