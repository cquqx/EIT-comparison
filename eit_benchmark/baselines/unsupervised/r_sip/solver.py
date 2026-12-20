import numpy as np
import torch
from torch import nn

from eit_benchmark.common import (
    CEM,
    best_homogeneous,
    element_to_pixel,
    pixel_grid,
    pixels,
    reading_mask,
    red_refine,
)


def normalised_jacobian(D, mask, refine):
    """J_norm = -(sigma_r / U_r) dU/dsigma_pixel at the best homogeneous sigma_r for V_r, on the inverse mesh refined
    `refine` times; dU/dsigma_pixel = sum of the element sensitivities of the pixel."""
    nodes, tri, el = D["nodes"], D["tri"], D["el"]
    for _ in range(refine):
        nodes, tri, el = red_refine(nodes, tri, el)
    cem = CEM(nodes, tri, el, D["z"], D["C"], D["M"])
    s_r = D.get("background") or best_homogeneous(
        cem, D["Vref"], len(tri)
    )  # known / calibrated background if given
    U, J = cem.jacobian(np.full(len(tri), s_r))
    grid = pixel_grid(D["nodes"], D["tri"])
    P = element_to_pixel(grid, nodes, tri)
    Jp = np.asarray((P.T @ J[mask].T).T)
    Ur = U.ravel()[mask]
    return -s_r * Jp / Ur[:, None], grid, s_r, (len(nodes), len(tri))


class ShallowMLP(nn.Module):
    """3-layer MLP: input G -> hidden H (LeakyReLU) -> output = pixels (Sigmoid; tanh with signed=True)."""

    def __init__(self, n_out, G=328, H=2000, signed=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(G, H), nn.LeakyReLU(), nn.Linear(H, n_out))
        self.out = torch.tanh if signed else torch.sigmoid

    def forward(self, rho):
        return self.out(self.net(rho))[0]


def to_image(x, idx, n):
    """Inside-pixel vector -> n x n image with 0 outside the domain (normalised background)."""
    return torch.zeros(n * n, dtype=x.dtype, device=x.device).index_copy(0, idx, x).reshape(n, n)


def tv_2d(img, eps=1e-10):
    """Isotropic TV with forward differences (Eqs. 6-8, 2-D)."""
    dh = torch.nn.functional.pad(img[1:] - img[:-1], (0, 0, 0, 1))
    dw = torch.nn.functional.pad(img[:, 1:] - img[:, :-1], (0, 1))
    return torch.sqrt(dh**2 + dw**2 + eps).sum()


def laplacian_2d(img):
    """||L sigma||^2 with the 5-point Laplacian stencil."""
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=img.dtype, device=img.device
    )[None, None]
    return (torch.nn.functional.conv2d(img[None, None], k, padding=1) ** 2).sum()


def train(J, V, grid):
    """Fit the shallow MLP to the differential measurements with the TV prior."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2024)
    Jt = torch.as_tensor(J, dtype=torch.float32, device=dev)
    Vt = torch.as_tensor(V, dtype=torch.float32, device=dev)
    idx = torch.tensor(np.flatnonzero(grid["inside"]), device=dev)
    N = J.shape[1]
    net = ShallowMLP(N).to(dev)
    rho = 0.1 * torch.rand(1, 328, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for _ in range(2000):
        opt.zero_grad(set_to_none=True)
        s = net(rho)
        loss = ((Vt - Jt @ s) ** 2).sum() + tv_2d(to_image(s, idx, grid["n"])) / N
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(rho).double().cpu().numpy()


def reconstruct(frame):
    mask = reading_mask(frame["C"], frame["M"], "independent")
    J, grid, s_r, _ = normalised_jacobian(frame, mask, int(len(frame["nodes"]) <= 4000))
    dv = (frame["V"] - frame["Vref"]).ravel()[mask] / frame["Vref"].ravel()[mask]
    return pixels(grid, s_r * (1 - train(J, dv, grid)))
