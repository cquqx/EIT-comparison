"""Input adapter and a deterministic two-target example."""
from pathlib import Path

import numpy as np

from eit_benchmark.common import CEM, disk_mesh, field


def load_frame(file):
    """Load the voltage and mesh fields only. Indices are zero-based."""
    names = dict(
        nodes="fem_nodes_cm",
        unit="nodes",
        tri="triangles",
        el="electrode_edges",
        z="contacts",
        C="current_pattern",
        M="measurement_pattern",
        V="observed_voltage_difference",
        Vref="background_voltage_difference",
        R="radius_cm",
        bg="background_sigma",
        floor="floor",
        ceil="ceil",
    )
    with np.load(file, allow_pickle=False) as data:
        long_names = "fem_nodes_cm" in data
        frame = {key: data[label if long_names else key] for key, label in names.items()}
    for key in ("R", "bg", "floor", "ceil"):
        frame[key] = float(frame[key].item())
    for key in ("nodes", "unit", "z", "C", "M", "V", "Vref"):
        frame[key] = np.asarray(frame[key], dtype=float)
    for key in ("tri", "el"):
        frame[key] = np.asarray(frame[key], dtype=np.int64)
    shape = (len(frame["C"]), len(frame["M"]))
    if frame["V"].shape != shape or frame["Vref"].shape != shape:
        raise ValueError(f"{file}: voltage matrices must have shape {shape}")
    if len(frame["el"]) != 16 or frame["C"].shape[1] != 16 or frame["M"].shape[1] != 16:
        raise ValueError(f"{file}: expected 16 electrodes")
    if not all(np.isfinite(v).all() for v in frame.values()):
        raise ValueError(f"{file}: non-finite input")
    frame["background"] = frame["bg"]
    return frame


def example():
    """Simulate a circle and square on a finer mesh than the reconstruction mesh."""
    radius, bg = 1.0, 1.31
    patterns = np.eye(16) - np.roll(np.eye(16), -1, axis=0)
    z = np.full(16, 0.01)
    nodes, tri, el = disk_mesh(1800, 96, radius, el_width=0.18)
    model = CEM(nodes, tri, el, z, patterns, patterns)
    x, y = nodes[tri].mean(axis=1).T
    sigma = np.full(len(tri), bg)
    sigma[(x + 0.36) ** 2 + (y - 0.19) ** 2 < 0.23**2] = 0.22
    sigma[(np.abs(x - 0.32) < 0.19) & (np.abs(y + 0.21) < 0.19)] = 0.07
    truth = field(nodes, tri, sigma)
    V, Vref = model.predict(sigma), model.predict(np.full(len(tri), bg))
    nodes, tri, el = disk_mesh(636, 52, radius, el_width=0.18)
    return (
        dict(
            nodes=nodes,
            unit=nodes / radius,
            tri=tri,
            el=np.asarray(el),
            z=z,
            C=patterns,
            M=patterns,
            V=V,
            Vref=Vref,
            R=radius,
            bg=bg,
            background=bg,
            floor=0.02,
            ceil=3.0,
        ),
        truth,
    )


def load_truth(folder):
    """Load an optional reference for export separately from the input frame."""
    for name in ("ground_truth_fine_5833.npz", "truth.npz"):
        file = folder / name
        if file.is_file():
            with np.load(file, allow_pickle=False) as data:
                tri = data["triangles"] if "triangles" in data else data["tri"]
                sigma = data["conductivity"] if "conductivity" in data else data["values"]
                return field(data["nodes"], tri, sigma)
    return None


def cases(directory=None):
    directory = Path.cwd() / "inputs" if directory is None else Path(directory)
    found = False
    if directory.exists():
        folders = [directory] + sorted(p for p in directory.iterdir() if p.is_dir())
        for folder in folders:
            for name in ("simulation_input.npz", "data.npz"):
                if (folder / name).is_file():
                    found = True
                    yield folder.name, load_frame(folder / name), load_truth(folder)
                    break
    if not found:
        if directory.exists() and any(directory.rglob("*.npz")):
            raise FileNotFoundError(
                "Expected simulation_input.npz or data.npz under inputs/ or inputs/<case>/"
            )
        yield "example", *example()
