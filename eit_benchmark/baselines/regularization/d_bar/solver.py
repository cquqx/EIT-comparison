"""Truncated t-exp D-bar inversion adapted from eit-banchlab."""

import numpy as np
from scipy.linalg import helmert, pinv

from eit_benchmark.common import CEM, pixel_grid, pixels
from eit_benchmark.common.linear import measurement_mask


class DBar:
    """Fit a reciprocal boundary map and solve on a small spectral disk."""

    def __init__(self, frame, mask, centres):
        n = len(frame["el"])
        basis = helmert(n).T
        drives, pairs = np.nonzero(mask.reshape(len(frame["C"]), -1))
        current = (frame["C"] @ basis)[drives]
        reading = (frame["M"] @ basis)[pairs]
        i, j = self.upper = np.triu_indices(n - 1)
        design = current[:, i] * reading[:, j]
        design += (i != j) * current[:, j] * reading[:, i]
        self.fit, rank = pinv(design, rtol=1e-5, return_rank=True)
        if rank == 0:
            raise ValueError("D-bar requires informative boundary measurements")

        self.bg = frame["bg"]
        cem = CEM(frame["nodes"], frame["tri"], frame["el"], frame["z"], basis.T, basis.T)
        reference = cem.predict(np.full(len(frame["tri"]), self.bg))
        values, vectors = np.linalg.eigh((reference + reference.T) / 2)
        if values.min() <= 0:
            raise ValueError("Expected a positive definite homogeneous electrode map")
        self.white = (vectors / np.sqrt(values)) @ vectors.T

        # Average traces on each electrode by two-point Gauss quadrature.
        step = 2.8 / 4
        axis = np.arange(-4, 5) * step
        wave = axis[None, :] + 1j * axis[:, None]
        k = wave[(abs(wave) > 0) & (abs(wave) <= 2.8)]
        self.k = k
        nodes = frame["unit"][:, 0] + 1j * frame["unit"][:, 1]
        traces = []
        for edges in frame["el"]:
            left, right = nodes[np.asarray(edges)].T
            half = (right - left) / (2 * np.sqrt(3))
            mid = (left + right) / 2
            trace = np.exp(1j * k[:, None] * mid) * np.cos(k[:, None] * half)
            traces.append(np.average(trace, axis=1, weights=abs(right - left)))
        self.trace = np.stack(traces, axis=1) @ basis
        self.test = self.trace[::-1].conj()

        z = (centres[:, 0] + 1j * centres[:, 1]) / frame["R"]
        self.phase = np.exp(-2j * np.real(z[:, None] * k))
        # Direct quadrature at the retained frequencies and at k = 0.
        offsets = k[:, None] - k
        weight = (step / (2 * np.pi)) ** 2
        self.kernel = np.divide(weight, offsets, out=np.zeros_like(offsets), where=offsets != 0)
        self.at_zero = -weight / k

    def scattering(self, differences):
        batch = len(differences)
        n = len(self.white)
        i, j = self.upper
        delta = np.zeros((batch, n, n))
        delta[:, i, j] = delta[:, j, i] = differences @ self.fit.T
        values, vectors = np.linalg.eigh(self.white @ delta @ self.white)
        values = np.maximum(values, -0.85)
        factors = self.white @ vectors
        inverse_change = (factors * (-values / (1 + values))[:, None, :]) @ factors.transpose(
            0, 2, 1
        )
        scattering = ((self.test @ inverse_change) * self.trace).sum(-1) / self.bg
        return np.where(np.abs(scattering) <= 8, scattering, 0) / self.k.conj()

    def images(self, differences):
        """Return relative contrast on the interior grid, in batches of eight."""
        scattering = self.scattering(differences)
        out = np.empty((len(scattering), len(self.phase)))
        for start in range(0, len(out), 8):
            block = slice(start, start + 8)
            data = scattering[block, None, :] * self.phase
            field = np.ones_like(data)
            for _ in range(6):
                field = 1 + (data * field.conj()) @ self.kernel.T
            mu = 1 + (data * field.conj()) @ self.at_zero
            out[block] = mu.real**2 - 1
        return out


def reconstruct(frame):
    """Recover conductivity from a truncated scattering transform on a unit disk."""
    mask = measurement_mask(frame)
    grid = pixel_grid(frame["nodes"], frame["tri"], 32)
    voltage = (frame["V"] - frame["Vref"]).ravel()[mask]
    model = DBar(frame, mask, grid["centres"])
    change = model.images(voltage[None])[0]
    return pixels(grid, np.clip(frame["bg"] * (1 + change), frame["floor"], frame["ceil"]))
