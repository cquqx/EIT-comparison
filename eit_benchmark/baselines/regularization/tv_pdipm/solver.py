import numpy as np
from scipy import sparse

from eit_benchmark.common import absolute, best_homogeneous, field


def tv_operator(nodes, tri):
    """TV_operator_2D: one row per interior edge (elements k, l sharing it): +len at k, -len at l."""
    first, rows = {}, []
    for k, t in enumerate(tri):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            if key in first:
                rows.append((np.linalg.norm(nodes[a] - nodes[b]), k, first[key]))
            else:
                first[key] = k
    L = np.asarray(rows)
    n = len(L)
    i = np.repeat(np.arange(n), 2)
    return sparse.csr_matrix(
        (np.c_[L[:, 0], -L[:, 0]].ravel(), (i, L[:, 1:].astype(int).ravel())), shape=(n, len(tri))
    )


def pdipm(
    cem,
    V,
    Vref,
    nodes,
    tri,
    s_hom,
    mode="absolute",
    alpha1=1e-2,
    alpha2=1e-5,
    beta=1e-4,
    maxiter=10,
):
    """primaldual_tvrecon_lsearch.m; absolute mode = the same iteration with U(s), J(s) recomputed each iteration."""
    A = tv_operator(nodes, tri)
    At = A.T.tocsr()
    n, m = A.shape
    lens = np.array([0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.5, 0.8, 1.0])
    decay = 0.7
    clip = (
        (lambda s: np.clip(s, 0.01 * s_hom, 100 * s_hom)) if mode == "absolute" else (lambda s: s)
    )
    if mode == "absolute":  # Gauss-Newton re-linearisation
        target, sim, jac = (
            V,
            (lambda s: cem.predict(s).ravel()),
            (lambda s: (lambda r: (r[0].ravel(), r[1]))(cem.jacobian(s))),
        )
        s = np.full(m, s_hom)
    else:  # the reference code: J fixed, linear model
        U0, J0 = cem.jacobian(np.full(m, s_hom))
        target = (V - Vref).ravel()
        sim, jac = (lambda s: J0 @ s), (lambda s: (J0 @ s, J0))
        s = np.zeros(m)
    target = np.asarray(target, float).ravel()
    obj = lambda s: 0.5 * float(np.sum((sim(s) - target) ** 2)) + alpha2 * float(
        np.abs(A @ s).sum()
    )
    vs, J = jac(s)
    s = clip(
        s
        + np.linalg.lstsq(
            np.vstack([J, alpha1 * A.toarray()]), np.r_[target - vs, np.zeros(n)], rcond=None
        )[0]
    )
    x = np.zeros(n)
    hist = [dict(iteration=1, objective=obj(s))]
    for it in range(2, maxiter + 1):  # while iter < maxiter (iter starts at 1)
        vs, J = jac(s)
        z = A @ s
        eta = np.sqrt(z * z + beta)
        Fd = 1 - x * z / eta
        B = J.T @ J + alpha2 * (At @ sparse.diags(Fd / eta) @ A).toarray()
        ds = -np.linalg.solve(B, alpha2 * (At @ (z / eta)) + J.T @ (vs - target))
        f = [obj(clip(s + l * ds)) if l > 0 else obj(s) for l in lens]  # line search
        k = int(np.argmin(f))
        s = clip(s + lens[k] * ds)
        dx = -x + z / eta + (Fd / eta) * (A @ ds)  # dual update (uses z, E, F before the step)
        lims = np.sign(dx)
        clear = lims - x
        dx[dx == 0] = 1e-6
        steps = clear / dx
        steps[steps == 0] = dx[steps == 0]
        x = x + min(1.0, 0.99 * steps.min()) * dx
        beta = max(beta * decay, 1e-12)
        decay *= 0.8
        hist.append(
            dict(
                iteration=it,
                objective=f[k],
                step_length=float(lens[k]),
                tv=float(np.abs(A @ s).sum()),
                data=0.5 * float(np.sum((sim(s) - target) ** 2)),
                beta=beta,
                max_abs_dual=float(np.abs(x).max()),
            )
        )
    return (s if mode == "absolute" else s_hom + s), hist


def reconstruct(frame):
    cem, V, blank = absolute(frame)
    nodes, tri = frame["nodes"], frame["tri"]
    sigma, _ = pdipm(cem, V, blank, nodes, tri, best_homogeneous(cem, V, len(tri)))
    return field(nodes, tri, sigma)
