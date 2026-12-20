import numpy as np

from eit_benchmark.common import absolute, best_homogeneous, field


def noser_gamma_by_nf(cem, s0, n_el, target, exponent=1.0, param="rho"):
    """gamma such that NF(gamma) = SNR_y / SNR_x = target for a centre target of radius 0.05 R (EIDORS nf_calc_linear:
    SNR = mean|signal| / mean std of the noise images, noise 0.01 std(U_hom) per reading).  With W = diag(A)^(e/2) and
    Jw = J W^-1 = U S V^T:  step = W^-1 V diag(s / (s^2 + gamma)) U^T data, so every NF(gamma) costs one product.
    """
    from scipy.optimize import brentq

    U0, Js = cem.jacobian(np.full(n_el, s0))
    J = Js * (-(s0**2)) if param == "rho" else Js
    w = np.sqrt(np.maximum((J * J).sum(0), 1e-300) ** exponent)
    Jw = J / w[None, :]
    Uq, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
    c = cem.nodes[cem.tri].mean(1)
    ctr = cem.nodes.mean(0)
    R = float(np.abs(cem.nodes - ctr).max())
    target_el = (((c - ctr) ** 2).sum(1) < (0.05 * R) ** 2).astype(float)
    if target_el.sum() == 0:
        target_el[np.argmin(((c - ctr) ** 2).sum(1))] = 1.0
    dpar = target_el * (-1 / s0 if param == "rho" else s0) * 0.01  # small centre perturbation
    sig_y = J @ dpar
    sd = 0.01 * float(np.std(U0.ravel(), ddof=1))
    a_sig = Uq.T @ sig_y  # signal in the left singular basis
    M = len(sig_y)
    snr_y = np.mean(np.abs(sig_y)) / (
        sd / np.sqrt(M)
    )  # std of a noise column sd e_i = sd / sqrt(M)

    def nf(g):  # as GREIT.noise_figure / EIDORS (std per column)
        f = sv / (sv**2 + g)
        x_sig = (Vt.T @ (f * a_sig)) / w
        X_noise = (
            (Vt.T * f[None, :]) @ Uq.T * sd / w[:, None]
        )  # column i = image of noise sd on reading i
        snr_x = np.mean(np.abs(x_sig)) / np.mean(np.std(X_noise, axis=0, ddof=1))
        return snr_y / snr_x

    smax = float(sv.max()) ** 2
    ts = np.linspace(np.log10(smax) - 14, np.log10(smax) + 4, 37)
    fs = np.array([nf(10**t) - target for t in ts])
    k = np.nonzero(np.sign(fs[:-1]) != np.sign(fs[1:]))[0]
    if len(k):
        t = brentq(lambda t: nf(10**t) - target, ts[k[0]], ts[k[0] + 1], xtol=1e-4)
    else:  # target out of reach: closest grid value
        t = float(ts[np.argmin(np.abs(fs))])
        print(
            f"WARNING: noise figure {target} not reachable (NF {fs.min()+target:.3g} .. {fs.max()+target:.3g}); "
            f"closest gamma used",
            flush=True,
        )
    gamma_abs = 10**t  # whitened gamma = NOSER gamma
    return gamma_abs, float(nf(gamma_abs))


def noser(cem, data, s0, n_el, gamma=0.01, exponent=1.0, param="rho"):
    """One step from the constant s0:  delta = (J^T J + gamma diag(J^T J)^exponent)^-1 J^T data,
    J = dU/drho (param 'rho', Cheney) or dU/dsigma (param 'sigma').  data = V - U(s0) (absolute) or V - V_ref
    (difference).  Returns the element conductivity, the raw step and the number of clipped elements.
    """
    sig0 = np.full(n_el, s0)
    _, Js = cem.jacobian(sig0)
    J = Js * (-(s0**2)) if param == "rho" else Js  # dU/drho = -sigma^2 dU/dsigma
    A = J.T @ J
    H = A + gamma * np.diag(np.diag(A) ** exponent)  # Eq. (24)
    step = np.linalg.solve(H, J.T @ data.ravel())  # Eq. (19) with F = -2 J^T data, F' ~ 2 H
    if param == "rho":
        rho = 1 / s0 + step
        floor = 1e-3 / s0
        clipped = int((rho < floor).sum())
        return 1 / np.maximum(rho, floor), step, clipped
    return s0 + step, step, 0


def reconstruct(frame):
    cem, V, _ = absolute(frame)
    ne = len(frame["tri"])
    s0 = best_homogeneous(cem, V, ne)
    data = V - cem.predict(np.full(ne, s0))
    gamma, _ = noser_gamma_by_nf(cem, s0, ne, 0.5)
    sigma, _, _ = noser(cem, data, s0, ne, gamma)
    return field(frame["nodes"], frame["tri"], sigma)
