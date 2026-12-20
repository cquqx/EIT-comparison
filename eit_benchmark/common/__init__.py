"""Complete electrode model and shared mesh operations."""
import math

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.spatial import Delaunay, cKDTree

from .element_cem import ElementCEM


class CEM(ElementCEM):
    """Shared FEM interface for the inverse solvers and PyTorch adjoint."""

    def __init__(self, nodes, tri, electrodes, z, current, measurement):
        super().__init__(nodes, tri, electrodes, current, measurement, z)
        self.tri = self.triangles

    def jacobian(self, sigma):
        readings, J = self.predict_jacobian(sigma)
        return readings, J.reshape(-1, len(self.tri))

    def solve(self, sigma):
        f = self.factor(sigma)
        x = f.solve(self.rhs)
        return f, x, x[self.n :].T @ self.measure.T

    def vjp(self, f, x, gU):
        """Voltage vector-Jacobian product by an adjoint solve."""
        lam = f.solve(self.adjoint_rhs @ gU.T)
        return -np.einsum(
            "tip,tij,tjp->t",
            lam[: self.n][self.tri],
            self.local_k,
            x[: self.n][self.tri],
            optimize=True,
        )


def best_homogeneous(cem, V, n_el):
    """argmin_s ||V - U(s 1)||^2, bounded Brent search on [0.05, 5]."""
    r = minimize_scalar(
        lambda s: float(((cem.predict(np.full(n_el, s)) - V) ** 2).sum()),
        bounds=(0.05, 5.0),
        method="bounded",
        options=dict(xatol=1e-7),
    )
    return float(r.x)


def red_refine(nodes, tri, electrodes):
    """Every triangle into four (electrode edges into two); on a circular boundary centred at 0 the new boundary
    midpoints are projected onto the circle, otherwise they stay on the boundary edge."""
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bset = {tuple(x) for x in u[c == 1]}
    rb = np.linalg.norm(nodes[np.unique(u[c == 1])], axis=1)
    circ = np.ptp(rb) <= 1e-8 * rb.mean()
    R = rb.mean()
    lookup, new = {}, [p for p in nodes]

    def mid(i, j):
        key = (min(i, j), max(i, j))
        if key not in lookup:
            p = 0.5 * (nodes[i] + nodes[j])
            lookup[key] = len(new)
            new.append(p / np.linalg.norm(p) * R if circ and key in bset else p)
        return lookup[key]

    out = []
    for a, b, c_ in tri:
        ab, bc, ca = mid(a, b), mid(b, c_), mid(c_, a)
        out += [(a, ab, ca), (ab, b, bc), (ca, bc, c_), (ab, bc, ca)]
    el = [[x for i, j in g for x in ((int(i), mid(i, j)), (mid(i, j), int(j)))] for g in electrodes]
    n2, t2 = np.asarray(new), np.asarray(out, np.int64)
    q = n2[t2]
    tw = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (
        q[:, 2, 0] - q[:, 0, 0]
    )
    t2[tw < 0] = t2[tw < 0][:, [0, 2, 1]]
    return n2, t2, el


def boundary_loop(nodes, tri):
    """Ordered boundary polygon of a simply connected mesh (contour_boundary)."""
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    nb = {}
    for a, b in u[c == 1]:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    start = int(u[c == 1][0, 0])
    loop, prev = [start], None
    while True:
        nxt = [v for v in nb[loop[-1]] if v != prev][0]
        if nxt == start:
            break
        prev = loop[-1]
        loop.append(nxt)
    return nodes[loop]


def reading_mask(C, M, mode):
    """Flattened (injection, reading) mask.  'nodrive': no reading on a current-carrying electrode; 'independent':
    additionally one of each reciprocal pair (drive pair <-> measurement pair); 'all'."""
    inj = [frozenset(np.nonzero(np.abs(c) > 1e-12)[0]) for c in C]
    mea = [frozenset(np.nonzero(np.abs(m) > 1e-12)[0]) for m in M]
    keep, seen = [], set()
    for i in inj:
        for m_ in mea:
            ok = mode == "all" or not (i & m_)
            if ok and mode == "independent":
                key = frozenset((i, m_))
                ok = key not in seen
                seen.add(key)
            keep.append(ok)
    return np.array(keep)


def pixel_grid(nodes, tri, n=64):
    """n x n pixels over the bounding box; pixels whose centre lies in the mesh are the unknowns (Sec. IV-B)."""
    import matplotlib.tri as mtri

    lo, hi = nodes.min(0), nodes.max(0)
    xg, yg = np.linspace(lo[0], hi[0], n + 1), np.linspace(lo[1], hi[1], n + 1)
    X, Y = np.meshgrid(0.5 * (xg[1:] + xg[:-1]), 0.5 * (yg[1:] + yg[:-1]), indexing="ij")
    inside = (
        mtri.Triangulation(nodes[:, 0], nodes[:, 1], tri).get_trifinder()(X.ravel(), Y.ravel()) >= 0
    )
    return dict(
        n=n,
        X=X,
        Y=Y,
        inside=inside,
        lo=lo,
        hi=hi,
        d=(xg[1] - xg[0], yg[1] - yg[0]),
        centres=np.c_[X.ravel(), Y.ravel()][inside],
    )


def element_to_pixel(grid, nodes, tri):
    """Sparse (elements x inside pixels): an element belongs to the inside pixel containing its centroid (else nearest)."""
    c = nodes[tri].mean(1)
    n = grid["n"]
    i = np.clip(((c[:, 0] - grid["lo"][0]) / grid["d"][0]).astype(int), 0, n - 1)
    j = np.clip(((c[:, 1] - grid["lo"][1]) / grid["d"][1]).astype(int), 0, n - 1)
    col = -np.ones(n * n, int)
    col[np.nonzero(grid["inside"])[0]] = np.arange(int(grid["inside"].sum()))
    k = col[i * n + j]
    bad = k < 0
    if bad.any():
        k[bad] = cKDTree(grid["centres"]).query(c[bad])[1]
    return sparse.csr_matrix(
        (np.ones(len(tri)), (np.arange(len(tri)), k)), shape=(len(tri), int(grid["inside"].sum()))
    )


def disk_mesh(n_elements, n_boundary, R=14.0, L=16, el_width=2.5):
    """Disk mesh with exactly n_elements triangles and (n_elements + n_boundary + 2) / 2 nodes (Euler).
    Boundary: electrode i (chord width el_width) centred at 90 - i 360/L deg (clockwise), split into m equal edges whose
    end points are mesh nodes; the remaining boundary nodes evenly inside the gaps.  Interior: centre node + staggered
    concentric rings (nodes per ring ~ radius), Delaunay.  Returns nodes (cm), triangles (CCW), electrode edges.
    """
    n_nodes = (n_elements + n_boundary + 2) // 2
    assert 2 * n_nodes - n_boundary - 2 == n_elements, "n_elements + n_boundary must be even"
    a_el = 2 * math.asin(el_width / (2 * R))
    m = max(1, round(a_el / (2 * math.pi / n_boundary)))
    rest = n_boundary - L * (m + 1)
    assert rest >= 0, "too few boundary nodes for the electrodes"
    ang, el_idx = [], []
    for i in range(L):
        th = math.pi / 2 - i * 2 * math.pi / L
        el_idx.append(list(range(len(ang), len(ang) + m + 1)))
        ang += [th + a_el / 2 - j * a_el / m for j in range(m + 1)]  # electrode i, clockwise
        g = (i + 1) * rest // L - i * rest // L  # gap to electrode i + 1
        lo, hi = th - 2 * math.pi / L + a_el / 2, th - a_el / 2
        ang += [hi - (j + 1) * (hi - lo) / (g + 1) for j in range(g)]
    ang = np.asarray(ang)
    pb = np.c_[R * np.cos(ang), R * np.sin(ang)]
    need = n_nodes - 1 - n_boundary
    K = max(2, round(R / (R * 2 * math.pi / n_boundary)))
    base = n_boundary * np.arange(1, K) / K
    lo, hi = 0.2, 5.0
    for _ in range(100):
        f = 0.5 * (lo + hi)
        lo, hi = (f, hi) if np.maximum(3, np.round(f * base)).sum() < need else (lo, f)
    nk = np.maximum(3, np.round(f * base).astype(int))
    i = len(nk) - 1
    while nk.sum() != need:
        nk[i] += int(np.sign(need - nk.sum()))
        i = i - 1 if i > 0 else len(nk) - 1
    pts = [np.zeros((1, 2))]
    for k, (rk, nn_) in enumerate(zip(R * np.arange(1, K) / K, nk)):
        a = np.pi / 2 + (np.arange(nn_) + 0.5 * (k % 2)) * 2 * np.pi / nn_
        pts.append(np.c_[rk * np.cos(a), rk * np.sin(a)])
    b0 = sum(len(p) for p in pts)
    P = np.vstack(pts + [pb])
    T = Delaunay(P).simplices.astype(np.int64)
    q = P[T]
    tw = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (
        q[:, 2, 0] - q[:, 0, 0]
    )
    T[tw < 0] = T[tw < 0][:, [0, 2, 1]]
    assert len(P) == n_nodes and len(T) == n_elements, (len(P), len(T))
    el = [[(b0 + a, b0 + b) for a, b in zip(g[:-1], g[1:])] for g in el_idx]
    return P, T, el


def absolute(frame):
    """Replace the measured blank by the blank on the inverse mesh."""
    cem = CEM(frame["nodes"], frame["tri"], frame["el"], frame["z"], frame["C"], frame["M"])
    blank = cem.predict(np.full(len(frame["tri"]), frame["bg"]))
    return cem, frame["V"] - frame["Vref"] + blank, blank


def field(nodes, triangles, values):
    """Coordinates and conductivity on the native finite element mesh."""
    values = np.asarray(values).ravel()
    if len(values) == len(nodes):
        sampling = "node"
        xy = nodes
    elif len(values) == len(triangles):
        sampling = "element"
        xy = nodes[triangles].mean(axis=1)
    else:
        raise ValueError("Conductivity and mesh sizes differ")
    return dict(nodes=nodes, triangles=triangles, conductivity=values, xy=xy, sampling=sampling)


def pixels(grid, values):
    xy = np.column_stack((grid["X"].ravel(), grid["Y"].ravel()))[grid["inside"]]
    return dict(xy=xy, conductivity=np.asarray(values).ravel(), sampling="pixel")
