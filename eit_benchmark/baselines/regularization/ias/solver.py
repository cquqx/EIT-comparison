import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from eit_benchmark.common import absolute, best_homogeneous, boundary_loop, field


def region_D(nodes, tri, margin):
    """Elements whose centroid is at least margin x max radius away from the boundary polygon."""
    c = nodes[tri].mean(1)
    a = boundary_loop(nodes, tri)
    ab = np.roll(a, -1, 0) - a
    t = np.clip(((c[:, None, :] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1)[None], 0, 1)
    d = np.linalg.norm(c[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
    return np.nonzero(d >= margin * np.linalg.norm(nodes - nodes.mean(0), axis=1).max())[0]


def increment_matrix(tri, inD):
    """L (Eq. 30): one row per interior edge with an element in D; +1 / -1 on its two elements, 0 for elements outside D."""
    pos = -np.ones(len(tri), int)
    pos[inD] = np.arange(len(inD))
    owner, R_, C_, V_, row = {}, [], [], [], 0
    for k, t in enumerate(tri):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            if key not in owner:
                owner[key] = k
                continue
            ent = [(pos[e], s) for e, s in ((owner.pop(key), 1.0), (k, -1.0)) if pos[e] >= 0]
            if ent:  # edge with at least one element in D
                for col, s in ent:
                    R_.append(row)
                    C_.append(col)
                    V_.append(s)
                row += 1
    return sparse.csr_matrix((V_, (R_, C_)), shape=(row, len(inD)))


def theta_update(zeta, vartheta, eta, r):
    """argmin_theta of Eq. (44) per component; lambda = theta / vartheta, t = zeta / sqrt(vartheta),
    g(lambda) = t^2 / (2 lambda) + lambda^r - eta log lambda (derived from Eq. 42, eta = r beta - 3/2).
    """
    t2 = zeta**2 / vartheta
    if r == 1:
        lam = 0.5 * (eta + np.sqrt(eta**2 + 2 * t2))
    elif r == 0.5:  # s = sqrt(lambda): s^3 - 2 eta s^2 - t^2 = 0
        lo = np.full_like(t2, 2 * eta)
        hi = 2 * eta + np.cbrt(t2) + 1e-12
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            pos = mid**3 - 2 * eta * mid**2 - t2 > 0
            hi = np.where(pos, mid, hi)
            lo = np.where(pos, lo, mid)
        lam = (0.5 * (lo + hi)) ** 2
    else:
        raise ValueError("r must be 1 or 1/2")
    return vartheta * lam


def phase2_parameters(eta1, vartheta1):
    """Compatibility conditions (51)-(52) for r1 = 1 -> r2 = 1/2:  eta1 / beta1 = (beta2 - 3)^2 / (beta2 (beta2 + 1)),
    vartheta2 = vartheta1 eta1 / (beta2 - 3)^2, eta2 = beta2 / 2 - 3/2 (beta1 = eta1 + 3/2)."""
    from scipy.optimize import brentq

    beta1 = eta1 + 1.5
    beta2 = brentq(
        lambda b: (b - 3) ** 2 / (b * (b + 1)) - eta1 / beta1, 3 + 1e-12, 1e8, xtol=1e-14
    )
    return beta2 / 2 - 1.5, vartheta1 * eta1 / (beta2 - 3) ** 2, beta2


def ias(
    cem,
    b,
    inD,
    Lm,
    sigma0,
    omega,
    eta=1e-5,
    vartheta_max=4.0,
    tol=2e-2,
    max_outer=50,
    n_lin=2,
    phase2=0,
    log=None,
):
    """MAP estimate of (zeta, theta) by IAS; xi = conductivity increments on the elements of D."""
    ne = len(cem.tri)
    m = b.size
    w = 1 / omega
    LtL = (Lm.T @ Lm).tocsc()
    fac = splu(LtL)

    def sig(xi):
        s = sigma0 + np.bincount(inD, xi, minlength=ne)
        return np.maximum(s, 1e-3 * sigma0), int((s < 1e-3 * sigma0).sum())

    _, J0 = cem.jacobian(np.full(ne, sigma0))
    G0 = (Lm @ fac.solve((w * J0[:, inD]).T)).T  # Sigma^-1/2 J(0) L^+  (m x N)
    sens2 = (G0**2).sum(0)
    vartheta = vartheta_max * sens2.min() / np.maximum(sens2, 1e-300)  # Eq. (54), max = 4
    xi = np.zeros(len(inD))
    theta = vartheta.copy()
    hist = []
    eta_, var_, r_ = eta, vartheta, 1.0
    p2 = None
    clipped = 0

    def zeta_update(xi, theta):
        nonlocal clipped
        for _ in range(n_lin):  # Gauss-Newton linearisations of Eq. (43)
            s, clipped = sig(xi)
            U, J = cem.jacobian(s)
            WJ = w * J[:, inD]
            B = splu((Lm.T @ sparse.diags(1 / theta) @ Lm).tocsc()).solve(
                WJ.T
            )  # (L^T D^-1 L)^-1 (W J)^T
            A = (sparse.diags(theta**-0.5) @ Lm @ B).T  # Sigma^-1/2 J L_theta^+  (m x N)
            r = w * (b - U.ravel()) + WJ @ xi
            z = np.linalg.solve(A @ A.T + np.eye(m), r)  # adjoint system (67)
            xi = B @ z  # xi = L_theta^+ A^T z
        return xi

    def gibbs(xi, theta, r_, eta_, var_):
        s, _ = sig(xi)
        res = w * (b - cem.predict(s).ravel())
        zeta = Lm @ xi
        lam = theta / var_
        return float(
            0.5 * res @ res
            + 0.5 * np.sum(zeta**2 / theta)
            + np.sum(lam**r_)
            - eta_ * np.sum(np.log(lam))
        ), float(res @ res)

    n_phase1 = 0
    for it in range(1, max_outer + phase2 + 1):
        if (
            it == n_phase1 + 1 and n_phase1 and phase2 and r_ == 1
        ):  # switch to the hybrid r = 1/2 model
            eta_, var_, beta2 = phase2_parameters(eta, vartheta)
            r_ = 0.5
            p2 = dict(eta2=eta_, beta2=beta2)
        xi = zeta_update(xi, theta)
        new = theta_update(Lm @ xi, var_, eta_, r_)
        rel = float(np.linalg.norm(new - theta) / np.linalg.norm(theta))
        theta = new
        G, chi2 = gibbs(xi, theta, r_, eta_, var_)
        hist.append(
            dict(
                iteration=it,
                r=r_,
                rel_theta_change=rel,
                gibbs=G,
                whitened_residual2=chi2,
                clipped=clipped,
            )
        )
        if log:
            log(f"it {it:3d} r {r_:g} rel dtheta {rel:.3e} G {G:.4e} |res|^2 {chi2:.4e} (m = {m})")
        if r_ == 1 and not n_phase1 and (rel < tol or it == max_outer):
            n_phase1 = it
            if not phase2:
                break
        if r_ == 0.5 and it >= n_phase1 + phase2:
            break
    s, clipped = sig(xi)
    return dict(
        sigma=s,
        xi=xi,
        theta=theta,
        vartheta=vartheta,
        history=hist,
        phase1_iterations=n_phase1,
        phase2=p2,
        clipped=clipped,
    )


def reconstruct(frame):
    cem, V, _ = absolute(frame)
    nodes, tri = frame["nodes"], frame["tri"]
    s0 = best_homogeneous(cem, V, len(tri))
    region = region_D(nodes, tri, 0.1)
    increments = increment_matrix(tri, region)
    result = ias(cem, V.ravel(), region, increments, s0, 1e-3 * np.max(np.abs(V)))
    return field(nodes, tri, result["sigma"])
