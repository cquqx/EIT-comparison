import numpy as np

from eit_benchmark.common import pixels, reading_mask
from eit_benchmark.common.pixel import pixel_model


def rbf_laplacian(centres, rho):
    """Eqs. (9)-(11): w_ij = exp(-|p_i - p_j|^2 / rho^2) on the pixel centres (normalised by the max radius),
    L = D - W."""
    W = np.exp(-((centres[:, None, :] - centres[None]) ** 2).sum(-1) / rho**2)
    np.fill_diagonal(W, 0.0)
    return np.diag(W.sum(1)) - W


def reference_rms(Jrel, centres_unit, n=20, seed=2026):
    """rms of Jrel s over a fixed set of scenes like the paper's synthetic data set (Sec. IV-A: one to four circles,
    triangles or squares, background 1, contrast +-0.5).  Stand-in for the constant 2.6037e-6 of runGLSLreal.m (the rms
    of the authors' EIDORS data, to which the measured dv is rescaled before norm_y): it puts the measured data in the
    amplitude range for which alpha1 / beta1 were tuned.  Shape sizes read off the paper's Fig. 4(a)-(d) (radius
    0.12-0.2 R, 1-3 objects); assumed: equal-area shapes of radius U(0.10, 0.20), centres uniform inside radius 0.9 - r,
    random sign and rotation, 20 scenes, fixed seed."""
    rng = np.random.default_rng(seed)
    x, y = centres_unit[:, 0], centres_unit[:, 1]
    acc = []
    for _ in range(n):
        s = np.zeros(len(x))
        for _ in range(int(rng.integers(1, 5))):
            r = rng.uniform(0.10, 0.20)
            d = (0.9 - r) * np.sqrt(rng.uniform())
            a = rng.uniform(0, 2 * np.pi)
            cx, cy, th, c = (
                d * np.cos(a),
                d * np.sin(a),
                rng.uniform(0, 2 * np.pi),
                rng.choice((-0.5, 0.5)),
            )
            dx, dy = x - cx, y - cy
            kind = int(rng.integers(3))
            if kind == 0:
                inside = dx * dx + dy * dy < r * r
            elif kind == 1:  # square of area pi r^2
                u_, v_ = dx * np.cos(th) + dy * np.sin(th), -dx * np.sin(th) + dy * np.cos(th)
                h = r * np.sqrt(np.pi) / 2
                inside = (np.abs(u_) < h) & (np.abs(v_) < h)
            else:  # equilateral triangle of area pi r^2
                rc = r * np.sqrt(4 * np.pi / (3 * np.sqrt(3)))
                P = [
                    (
                        cx + rc * np.cos(th + k * 2 * np.pi / 3),
                        cy + rc * np.sin(th + k * 2 * np.pi / 3),
                    )
                    for k in range(3)
                ]
                cr = [
                    (P[(k + 1) % 3][0] - P[k][0]) * (y - P[k][1])
                    - (P[(k + 1) % 3][1] - P[k][1]) * (x - P[k][0])
                    for k in range(3)
                ]
                inside = ((cr[0] > 0) & (cr[1] > 0) & (cr[2] > 0)) | (
                    (cr[0] < 0) & (cr[1] < 0) & (cr[2] < 0)
                )
            s[inside] = c
        acc.append(np.mean((Jrel @ s) ** 2))
    return float(np.sqrt(np.mean(acc)))


def soft(x, T):
    T = T + np.finfo(float).eps
    y = np.maximum(np.abs(x) - T, 0)
    return y / (y + T) * x


def pnp_step(z, inside, width, denoiser):
    """Author's PnP block: pixels -> width x width image (0 outside), min-max to [0, 1], mirror padding to a multiple
    of 8, denoise, crop, undo the scaling, back to the inside pixels."""
    pad = np.zeros(width * width)
    pad[inside] = z
    pad = pad.reshape(width, width)
    pmin = pad.min()
    scale = pad.max() - pad.min() + 1e-12
    pad = (pad - pmin) / scale
    h_old, w_old = pad.shape
    hp = (h_old // 8 + 1) * 8 - h_old
    wp = (w_old // 8 + 1) * 8 - w_old
    pad = np.concatenate([pad, pad[::-1]], 0)[: h_old + hp]
    pad = np.concatenate([pad, pad[:, ::-1]], 1)[:, : w_old + wp]
    pad = denoiser(pad)[:h_old, :w_old] * scale + pmin
    return pad.ravel()[inside]


def pnpeit(J, u, alpha1, beta1, L, inside, width, denoiser=None, al_iters=100, tol=1e-4, log=None):
    """min 1/2 ||J s - u||^2 + alpha1 ||s||_1 + beta1/2 s' L s (+ PnP prior) by ADMM (PnPEIT.m): mu = 10 alpha1 + 0.01,
    x = (J'J + mu I + beta1 L)^-1 (J'u + mu (z + d)), z = soft(x - d, alpha1 / mu) [-> denoiser], d = d - (x - z);
    every 10 iterations: residuals, mu x2 or /2 when one residual exceeds 10 x the other."""
    N = J.shape[1]
    if alpha1 == 0 and beta1 == 0:
        return np.linalg.pinv(J) @ u, []
    mu = 10 * alpha1 + 0.01
    UF, sF, _ = np.linalg.svd(J.T @ J)
    x = UF @ ((UF.T @ (J.T @ u)) / (sF + mu))
    z = x.copy()
    d = 0 * z
    tol1 = tol2 = np.sqrt(N) * tol
    i, res_p, res_d, hist = 1, np.inf, np.inf, []
    IF = np.linalg.pinv(J.T @ J + mu * np.eye(N) + beta1 * L)
    Ju = J.T @ u
    while i <= al_iters and (abs(res_p) > tol1 or abs(res_d) > tol2):
        if i % 10 == 1:
            z0 = z
        x = IF @ (Ju + mu * (z + d))
        z = soft(x - d, alpha1 / mu)
        if denoiser is not None:
            z = pnp_step(z, inside, width, denoiser)
        d = d - (x - z)
        if i % 10 == 1:
            res_p = np.linalg.norm(x - z)
            res_d = mu * np.linalg.norm(z - z0)
            hist.append((i, res_p, res_d, mu))
            if log:
                log(f" i = {i}, res_p = {res_p:.6f}, res_d = {res_d:.6f}")
            changed = False
            if res_p > 10 * res_d:
                mu, d, changed = mu * 2, d / 2, True
            elif res_d > 10 * res_p:
                mu, d, changed = mu / 2, d * 2, True
            if changed:
                IF = np.linalg.pinv(J.T @ J + mu * np.eye(N) + beta1 * L)
        i += 1
    return z, hist


def reconstruct(frame):
    nodes = frame["nodes"]
    mask = reading_mask(frame["C"], frame["M"], "nodrive")
    J, grid, s0, _ = pixel_model(frame, mask, 39, int(len(nodes) <= 4000))
    u = (frame["V"] - frame["Vref"]).ravel()[mask]
    rms = np.sqrt(np.mean(u**2))
    if rms == 0:
        return pixels(grid, np.full(J.shape[1], s0))
    center = nodes.mean(axis=0)
    xy = (grid["centres"] - center) / np.linalg.norm(nodes - center, axis=1).max()
    ref = reference_rms(J * s0, xy)
    L = rbf_laplacian(xy, 0.1)
    ds, _ = pnpeit(J * s0 / ref, u / rms, 0.25, 0.25, L, grid["inside"], 39)
    return pixels(grid, s0 + ds * s0 * rms / ref)
