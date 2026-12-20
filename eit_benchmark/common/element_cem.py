"""Elementwise complete electrode model with adjoint solves."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class ElementCEM:
    def __init__(self, nodes, triangles, electrodes, current, measurement, impedance):
        self.nodes, self.triangles = nodes, triangles
        self.n = len(nodes)
        p = nodes[triangles]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        twice = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if np.any(twice <= 0):
            raise ValueError("Nonpositive FEM triangle")
        self.areas = twice / 2
        g = (
            np.stack(
                [
                    np.c_[p[:, 1, 1] - p[:, 2, 1], p[:, 2, 0] - p[:, 1, 0]],
                    np.c_[p[:, 2, 1] - p[:, 0, 1], p[:, 0, 0] - p[:, 2, 0]],
                    np.c_[p[:, 0, 1] - p[:, 1, 1], p[:, 1, 0] - p[:, 0, 0]],
                ],
                axis=1,
            )
            / twice[:, None, None]
        )
        self.local_k = self.areas[:, None, None] * np.einsum("tij,tkj->tik", g, g)
        self.rows = np.repeat(triangles, 3, axis=1).ravel()
        self.cols = np.tile(triangles, (1, 3)).ravel()
        L = len(electrodes)
        basis = np.vstack([np.ones((1, L - 1)), -np.eye(L - 1)])
        contact = sparse.lil_matrix((self.n, self.n))
        coupling, mass = np.zeros((self.n, L)), np.zeros(L)
        for j, group in enumerate(electrodes):
            for left, right in group:
                value = np.linalg.norm(nodes[left] - nodes[right]) / impedance[j]
                contact[left, left] += value / 3
                contact[right, right] += value / 3
                contact[left, right] += value / 6
                contact[right, left] += value / 6
                coupling[left, j] += value / 2
                coupling[right, j] += value / 2
                mass[j] += value
        c = coupling @ basis
        self.fixed = sparse.bmat(
            [
                [contact.tocsc(), sparse.csc_matrix(-c)],
                [sparse.csc_matrix(-c.T), sparse.csc_matrix(basis.T @ np.diag(mass) @ basis)],
            ],
            format="csc",
        )
        self.measure = measurement @ basis
        self.rhs = np.vstack([np.zeros((self.n, len(current))), (current @ basis).T])
        self.adjoint_rhs = np.vstack([np.zeros((self.n, len(self.measure))), self.measure.T])

    def factor(self, sigma_e):
        if not np.isfinite(sigma_e).all() or sigma_e.min() <= 0:
            raise ValueError("Nonpositive conductivity")
        value = (sigma_e[:, None, None] * self.local_k).ravel()
        k = sparse.coo_matrix((value, (self.rows, self.cols)), shape=self.fixed.shape).tocsc()
        return splu(k + self.fixed)

    def predict(self, sigma_e):
        u = self.factor(sigma_e).solve(self.rhs).T
        return u[:, self.n :] @ self.measure.T

    def predict_jacobian(self, sigma_e):
        """Voltages (P x M) and dV/dsigma_e (P x M x Ne) by the exact adjoint."""
        f = self.factor(sigma_e)
        u = f.solve(self.rhs).T
        w = f.solve(self.adjoint_rhs).T[:, : self.n]
        jac = -np.einsum(
            "pti,tij,mtj->pmt",
            u[:, : self.n][:, self.triangles],
            self.local_k,
            w[:, self.triangles],
            optimize=True,
        )
        return u[:, self.n :] @ self.measure.T, jac
