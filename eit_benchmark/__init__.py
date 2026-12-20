"""Benchmark 2D EIT reconstruction methods on a shared voltage frame."""

from .models import CATEGORIES, METHODS, get_method

__all__ = ["CATEGORIES", "METHODS", "example", "get_method", "load_frame", "reconstruct"]


def example():
    """Return a simulated voltage frame and its reference conductivity field."""
    from .data import example as simulate

    return simulate()


def load_frame(file):
    """Read a simulation_input.npz or data.npz file as a reconstruction frame."""
    from .data import load_frame as read

    return read(file)


def reconstruct(frame, method="NOSER"):
    """Reconstruct one frame. Return xy, conductivity, sampling and any mesh arrays.

    Method names are case-insensitive. Hyphens and underscores are interchangeable.
    """
    return get_method(method)(frame)
