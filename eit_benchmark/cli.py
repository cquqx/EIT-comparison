"""Run selected EIT methods, a category or the full benchmark on an input directory or the built-in example."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from . import CATEGORIES, METHODS, reconstruct
from .models import resolve_name


def save(path, result):
    import numpy as np

    xy, sigma = result["xy"], result["conductivity"]
    if xy.shape != (len(sigma), 2) or sigma.ndim != 1 or len(sigma) == 0:
        raise ValueError(f"Invalid field dimensions for {path.name}")
    if not np.isfinite(xy).all() or not np.isfinite(sigma).all():
        raise FloatingPointError(f"Non-finite reconstruction in {path.name}")
    np.savez_compressed(path, **result)


def main(directory=None, argv=None):
    """Use the caller's working directory for the installed command."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--method", nargs="+", metavar="NAME", help="Run one or more methods in the requested order"
    )
    selection.add_argument("--category", choices=tuple(CATEGORIES), help="Run only this group")
    parser.add_argument("--list", action="store_true", help="List methods by category and exit")
    args = parser.parse_args(argv)
    selected = CATEGORIES[args.category] if args.category else METHODS
    if args.method:
        try:
            selected = tuple(dict.fromkeys(resolve_name(name) for name in args.method))
        except ValueError as error:
            parser.error(str(error))
    if args.list:
        for group, methods in CATEGORIES.items():
            matching = [name for name in methods if name in selected]
            if not matching:
                continue
            print(f"{group} ({len(matching)})")
            for method in matching:
                print(f"  {METHODS.index(method)+1:02d}  {method}")
        return

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")

    from .data import cases

    root = Path.cwd() if directory is None else Path(directory)
    for case, frame, truth in cases(root / "inputs"):
        folder = root / "results" / case
        folder.mkdir(parents=True, exist_ok=True)
        if truth is not None:
            save(folder / "00_Truth.npz", truth)
        reference = None
        for count, name in enumerate(selected, 1):
            index = METHODS.index(name) + 1
            print(f"[{case}] {count}/{len(selected)} {name}", flush=True)
            start = perf_counter()
            if name == "NASDIP" and reference is not None:
                from .baselines.unsupervised.nasdip.solver import reconstruct_from_noser

                result = reconstruct_from_noser(frame, reference)
            else:
                result = reconstruct(frame, method=name)
            if name == "NOSER":
                reference = result
            save(folder / f"{index:02d}_{name}.npz", result)
            print(f'  {len(result["xy"])} samples, {perf_counter()-start:.1f} s', flush=True)
        print(f"Saved to {folder}", flush=True)
