"""Load registered EIT solvers by name."""

from .model_loader import CATEGORIES, METHODS, get_method, resolve_name

__all__ = ["CATEGORIES", "METHODS", "get_method", "resolve_name"]
