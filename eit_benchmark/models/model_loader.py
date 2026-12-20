"""Lazy solver registry. Insertion order defines stable output file numbers."""

from importlib import import_module
from types import MappingProxyType

_GROUPS = {
    "NOSER": "regularization",
    "DeepEIT": "unsupervised",
    "NASDIP": "unsupervised",
    "FFP": "unsupervised",
    "GLSL": "regularization",
    "GAT": "unsupervised",
    "MR-EIT": "unsupervised",
    "R-SIP": "unsupervised",
    "SULEIT": "unsupervised",
    "GREIT": "supervised",
    "TV-PDIPM": "regularization",
    "IAS": "regularization",
    "BP": "regularization",
    "Tikhonov": "regularization",
    "TSVD": "regularization",
    "Gauss-Newton": "regularization",
    "Landweber": "regularization",
    "CGLS": "regularization",
    "L1-FISTA": "regularization",
    "SIREN": "unsupervised",
    "WIRE-real": "unsupervised",
    "Tikhonov-UNet": "supervised",
    "FC-UNet": "supervised",
    "Learned-Iterative": "supervised",
    "FNO": "supervised",
    "D-bar": "regularization",
    "Gaussian-MAP": "regularization",
    "OMP": "regularization",
    "GaborNet": "unsupervised",
    "KAN": "unsupervised",
    "ResMLP": "supervised",
    "POD-DeepONet": "supervised",
    "GIN": "supervised",
    "U-Transformer": "supervised",
    "Deep-D-bar": "supervised",
}

METHODS = tuple(_GROUPS)
CATEGORIES = MappingProxyType(
    {
        group: tuple(name for name, category in _GROUPS.items() if category == group)
        for group in ("regularization", "unsupervised", "supervised")
    }
)


def _slug(name):
    return name.strip().lower().replace("-", "_")


_LOOKUP = {_slug(name): name for name in METHODS}
_LOOKUP["rsip"] = "R-SIP"


def resolve_name(name):
    """Resolve a user-facing name against the known methods only."""
    key = _slug(name)
    if key not in _LOOKUP:
        raise ValueError(f"Unknown method {name!r}. Choose from {', '.join(METHODS)}.")
    return _LOOKUP[key]


def get_method(name):
    """Return one baseline's reconstruct(frame) callable without loading others."""
    name = resolve_name(name)
    package = f"eit_benchmark.baselines.{_GROUPS[name]}.{_slug(name)}"
    return import_module(package).reconstruct
