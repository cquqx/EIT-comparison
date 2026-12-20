import math

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar

from eit_benchmark.common import (
    CEM,
    best_homogeneous,
    boundary_loop,
    pixel_grid,
    pixels,
    reading_mask,
    red_refine,
)


def circle_mapping(nodes, tri, xyr, n_interp=5):
    """mk_c2f_circ_mapping (2-D): fraction of the (n+1)(n+2)/2 interpolation points of every element inside each
    circle, rescaled so that sum_e area_e c_e = pi r^2.  xyr (3, N).  Returns a sparse (elements, N) matrix.
    """
    I = np.array(
        [(i, j, n_interp - i - j) for i in range(n_interp + 1) for j in range(n_interp + 1 - i)],
        float,
    )
    W = (I + 1 / 3) / (n_interp + 1)  # barycentric weights (triangle_interpolation)
    pts = np.einsum("qk,tkd->tqd", W, nodes[tri])  # (elements, points, 2)
    p = nodes[tri]
    area = 0.5 * np.abs(
        (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    )
    rows, cols, vals = [], [], []
    for k, (x, y, r) in enumerate(xyr.T):
        frac = (((pts[..., 0] - x) ** 2 + (pts[..., 1] - y) ** 2) < r * r).mean(1)
        nz = np.nonzero(frac)[0]
        if len(nz):
            rows.append(nz)
            cols.append(np.full(len(nz), k))
            vals.append(frac[nz] * math.pi * r * r / float(area[nz] @ frac[nz]))
    return sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(tri), xyr.shape[1]),
    )


def training_targets(nodes, contour, Nsim, target_size):
    """stim_targets, distr 3 ("fixed, uniform"): ndgrid over [-lim, lim]^2 around the node mean with
    ceil(sqrt(Nsim / frac)) points per axis (frac = contour area / box area), points inside the contour, radius
    target_size x mean(maxx, maxy)."""
    from matplotlib.path import Path as MPath

    ctr = nodes.mean(0)
    maxx, maxy = np.abs(nodes - ctr).max(0)
    lim = max(maxx, maxy)
    x, y = contour[:, 0], contour[:, 1]
    frac = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / (2 * lim) ** 2
    g = np.linspace(-lim, lim, math.ceil(math.sqrt(Nsim / frac)))
    X, Y = np.meshgrid(g + ctr[0], g + ctr[1], indexing="ij")
    P = np.c_[X.ravel(order="F"), Y.ravel(order="F")]
    P = P[MPath(contour).contains_points(P)]
    return np.c_[P, np.full(len(P), target_size * 0.5 * (maxx + maxy))].T


def desired_images(grid, xy, radius, kind="original", sub=5):
    """Desired image of every training target (columns), inside pixels only.  radius = fraction of half the larger
    extent.  'original': fraction of sub x sub sub-points of each pixel inside the circle (GREIT_desired_img_original);
    'sigmoid': pixel average of 1 / (1 + exp(s (|r - r0| - R))), s = 10 / R (GREIT_desired_img_sigmoid).
    """
    half = 0.5 * max(grid["hi"] - grid["lo"])
    R = radius * half
    o = (np.arange(sub) + 0.5) / sub - 0.5
    sx = (grid["X"].ravel()[grid["inside"]][:, None] + o[None, :] * grid["d"][0])[:, :, None]
    sy = (grid["Y"].ravel()[grid["inside"]][:, None] + o[None, :] * grid["d"][1])[:, None, :]
    D = np.empty((int(grid["inside"].sum()), xy.shape[1]))
    for k, (x0, y0) in enumerate(xy.T):
        d = np.sqrt((sx - x0) ** 2 + (sy - y0) ** 2)
        D[:, k] = (
            (d < R).mean((1, 2))
            if kind == "original"
            else (1 / (1 + np.exp(np.clip(10 / R * (d - R), -50, 50)))).mean((1, 2))
        )
    return D


def greit_matrix(PJt, YYt, mean_abs_Y, w):
    """calc_GREIT_RM / calc_RM: RM = D Y^T (Y Y^T + (w mean|Y|)^2 I)^-1."""
    M = YYt + (w * mean_abs_Y) ** 2 * np.eye(len(YYt))
    return np.linalg.solve(M, PJt.T).T  # M is symmetric


def noise_figure(RM, sig_y, noise_y):
    """nf_calc_linear: NF = SNR_y / SNR_x, SNR = mean|signal| / mean(std(noise columns)) (uniform pixels: no volume)."""
    snr_x = np.mean(np.abs(RM @ sig_y)) / np.mean(np.std(RM @ noise_y, axis=0, ddof=1))
    snr_y = np.mean(np.abs(sig_y)) / np.mean(np.std(noise_y, axis=0, ddof=1))
    return snr_y / snr_x


def choose_weight(nf_of_w, target):
    """bounded_search: minimise (NF(10^t) - target)^2 over t in [-2, 2], widen a bound the result is within 0.1 of;
    NF must match within 1 %."""
    obj = lambda t: (nf_of_w(10**t) - target) ** 2
    lo, hi = -2.0, 2.0
    for _ in range(20):
        r = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-4))
        if abs(r.x - hi) < 0.1:
            hi += 2
        elif abs(r.x - lo) < 0.1:
            lo -= 2
        else:
            break
    w = 10 ** float(r.x)
    nf = nf_of_w(w)
    if abs(nf - target) / target >= 0.01:
        raise RuntimeError(f"cannot reach noise figure {target} (got {nf:.4f} at weight {w:.3g})")
    return w, nf


def build_greit(D):
    """mk_GREIT_model: training CEM, Jacobian at sigma_hom, targets, desired images, NF-chosen weight, matrix."""
    nodes, tri = D["nodes"], D["tri"]
    tn, tt, te = red_refine(nodes, tri, D["el"]) if len(nodes) <= 4000 else (nodes, tri, D["el"])
    cem = CEM(tn, tt, te, D["z"], D["C"], D["M"])
    mask = reading_mask(D["C"], D["M"], "nodrive")
    s_hom = D.get("background") or best_homogeneous(
        cem, D["Vref"], len(tt)
    )  # known / calibrated background if given
    vh_full, J = cem.jacobian(np.full(len(tt), s_hom))
    vh = vh_full.ravel()[mask]
    J = J[mask] * s_hom  # target contrast sigma_hom: relative image
    Jn = J / vh[:, None]
    contour = boundary_loop(nodes, tri)
    xyr = training_targets(tn, contour, 1000, 0.05)
    Y = np.asarray((circle_mapping(tn, tt, xyr).T @ Jn.T).T)  # measurements x targets
    grid = pixel_grid(nodes, tri, 32)
    Dimg = desired_images(grid, xyr[:2], 0.2, "original")
    PJt, YYt, mean_abs_Y = Dimg @ Y.T, Y @ Y.T, float(np.mean(np.abs(Y)))
    ctr = tn.mean(0)
    r_nf = 0.05 * 0.5 * float((tn.max(0) - tn.min(0)).max())  # noise_figure_targets
    sig_y = Jn @ circle_mapping(tn, tt, np.array([[ctr[0]], [ctr[1]], [r_nf]])).toarray().ravel()
    noise_y = 0.01 * np.std(vh, ddof=1) * np.eye(len(vh))
    noise_y = noise_y / vh[:, None]
    nf_of_w = lambda w: noise_figure(greit_matrix(PJt, YYt, mean_abs_Y, w), sig_y, noise_y)
    w, nf = choose_weight(nf_of_w, 0.5)
    kc = int(np.argmin(((xyr[:2].T - ctr) ** 2).sum(1)))  # training target nearest the centre
    kappa = (
        math.pi * float(xyr[2, kc]) ** 2 / (grid["d"][0] * grid["d"][1] * float(Dimg[:, kc].sum()))
    )
    return dict(
        RM=greit_matrix(PJt, YYt, mean_abs_Y, w),
        grid=grid,
        mask=mask,
        vh=vh,
        s_hom=s_hom,
        w=w,
        nf=nf,
        kappa=kappa,
        n_targets=xyr.shape[1],
        training_mesh=(len(tn), len(tt)),
        tn=tn,
        tt=tt,
        Jn=Jn,
    )


def reconstruct(frame):
    g = build_greit(frame)
    mask = g["mask"]
    y = frame["V"].ravel()[mask] / frame["Vref"].ravel()[mask] - 1
    return pixels(g["grid"], g["s_hom"] * (1 + g["kappa"] * (g["RM"] @ y)))
