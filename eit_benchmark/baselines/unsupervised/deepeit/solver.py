import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eit_benchmark.common import absolute, best_homogeneous, field


class Concat(nn.Module):
    def __init__(self, dim, *modules):
        super().__init__()
        self.dim = dim
        for i, m in enumerate(modules):
            self.add_module(str(i), m)

    def forward(self, x):
        out = [m(x) for m in self._modules.values()]
        h, w = min(o.shape[2] for o in out), min(o.shape[3] for o in out)
        out = [
            o[
                :,
                :,
                (o.shape[2] - h) // 2 : (o.shape[2] - h) // 2 + h,
                (o.shape[3] - w) // 2 : (o.shape[3] - w) // 2 + w,
            ]
            for o in out
        ]
        return torch.cat(out, dim=self.dim)


def conv(cin, cout, k, stride=1):
    """Reflection padding + Conv2d (pad='reflection', downsample_mode='stride' of the DIP code)."""
    return nn.Sequential(
        nn.ReflectionPad2d((k - 1) // 2), nn.Conv2d(cin, cout, k, stride, padding=0, bias=True)
    )


def act():
    return nn.LeakyReLU(0.2, inplace=True)


def add(seq, *modules):
    """Append with 1-based names, as torch.nn.Module.add in the DIP code (state_dict keys interchangeable)."""
    for m in modules:
        seq.add_module(str(len(seq) + 1), m)


def skip(
    cin=1,
    cout=1,
    down=(8, 16, 32, 64, 128),
    up=(8, 16, 32, 64, 128),
    skips=(0, 0, 0, 4, 4),
    k_down=3,
    k_up=3,
    k_skip=1,
    upsample="bilinear",
):
    model = nn.Sequential()
    tmp = model
    depth = cin
    last = len(down) - 1
    for i in range(len(down)):
        deeper, sk = nn.Sequential(), nn.Sequential()
        add(tmp, Concat(1, sk, deeper) if skips[i] else deeper)
        add(tmp, nn.BatchNorm2d(skips[i] + (up[i + 1] if i < last else down[i])))
        if skips[i]:
            add(sk, conv(depth, skips[i], k_skip), nn.BatchNorm2d(skips[i]), act())
        add(deeper, conv(depth, down[i], k_down, 2), nn.BatchNorm2d(down[i]), act())
        add(deeper, conv(down[i], down[i], k_down), nn.BatchNorm2d(down[i]), act())
        main = nn.Sequential()
        if i == last:
            k = down[i]
        else:
            add(deeper, main)
            k = up[i + 1]
        add(deeper, nn.Upsample(scale_factor=2, mode=upsample))
        add(tmp, conv(skips[i] + k, up[i], k_up), nn.BatchNorm2d(up[i]), act())
        add(tmp, conv(up[i], up[i], 1), nn.BatchNorm2d(up[i]), act())  # need1x1_up
        depth = down[i]
        tmp = main
    add(model, conv(up[0], cout, 1), nn.Sigmoid())
    return model


class CEM:
    """[K(sigma) + A_z, -C_z D; -D^T C_z^T, D^T M_z D] [u; gamma] = [0; D^T I],  U = D gamma,  readings = U M^T.
    sigma nodal P1, element value = mean of its 3 nodes; D = [1 ... 1; -I] (reduced electrode basis).
    """

    def __init__(self, nodes, tri, electrodes, z, current, measurement, device="cpu"):
        dt = torch.float64
        self.dev = device
        nodes = np.asarray(nodes, float)
        tri = np.asarray(tri, np.int64)
        n, L = len(nodes), len(electrodes)
        p = nodes[tri]
        tw = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (
            p[:, 1, 1] - p[:, 0, 1]
        )
        if np.any(tw <= 0):
            raise ValueError("triangles must be counter-clockwise and non-degenerate")
        g = (
            np.stack(
                [
                    np.c_[p[:, 1, 1] - p[:, 2, 1], p[:, 2, 0] - p[:, 1, 0]],
                    np.c_[p[:, 2, 1] - p[:, 0, 1], p[:, 0, 0] - p[:, 2, 0]],
                    np.c_[p[:, 0, 1] - p[:, 1, 1], p[:, 1, 0] - p[:, 0, 0]],
                ],
                1,
            )
            / tw[:, None, None]
        )
        self.kloc = torch.tensor(
            (tw / 2)[:, None, None] * np.einsum("tij,tkj->tik", g, g), dtype=dt, device=device
        )
        self.tri = torch.tensor(tri, device=device)
        self.idx = torch.tensor(
            (np.repeat(tri, 3, 1) * (n + L - 1) + np.tile(tri, (1, 3))).ravel(), device=device
        )
        Az, Cz, Mz = np.zeros((n, n)), np.zeros((n, L)), np.zeros(L)
        for j, edges in enumerate(electrodes):
            for a, b in edges:
                s = np.linalg.norm(nodes[a] - nodes[b]) / z[j]  # exact P1 edge integrals
                Az[a, a] += s / 3
                Az[b, b] += s / 3
                Az[a, b] += s / 6
                Az[b, a] += s / 6
                Cz[a, j] += s / 2
                Cz[b, j] += s / 2
                Mz[j] += s
        D = np.vstack([np.ones((1, L - 1)), -np.eye(L - 1)])
        fixed = np.block([[Az, -Cz @ D], [-(Cz @ D).T, D.T @ np.diag(Mz) @ D]])
        self.fixed = torch.tensor(fixed, dtype=dt, device=device)
        rhs = np.vstack([np.zeros((n, len(current))), (np.asarray(current, float) @ D).T])
        self.rhs = torch.tensor(rhs, dtype=dt, device=device)
        self.meas = torch.tensor(np.asarray(measurement, float) @ D, dtype=dt, device=device)
        self.n, self.L = n, L

    def readings(self, sigma):
        """sigma: (n,) float64 tensor -> (injections, readings)."""
        se = sigma[self.tri].mean(1)
        K = torch.zeros((self.n + self.L - 1) ** 2, dtype=sigma.dtype, device=self.dev)
        K = K.index_add(0, self.idx, (se[:, None, None] * self.kloc).reshape(-1)).reshape(
            self.n + self.L - 1, -1
        )
        x = torch.cholesky_solve(self.rhs, torch.linalg.cholesky(K + self.fixed))
        return x[self.n :].T @ self.meas.T


def reconstruct(frame):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nodes, tri = frame["nodes"], frame["tri"]
    sparse_cem, V, _ = absolute(frame)
    s_hom = best_homogeneous(sparse_cem, V, len(tri))
    cem = CEM(nodes, tri, frame["el"], frame["z"], frame["C"], frame["M"], dev)
    target = torch.tensor(V, dtype=torch.float64, device=dev)
    torch.manual_seed(2024)
    net = skip().to(dev).train()
    z = 0.1 * torch.rand(1, 1, 128, 128, device=dev)
    grid = torch.tensor(frame["unit"], dtype=torch.float32, device=dev).reshape(1, 1, -1, 2)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    accepted = None
    for _ in range(5000):
        opt.zero_grad(set_to_none=True)
        img = 2 * s_hom * net(z)
        sigma = (
            F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
            .reshape(-1)
            .double()
        )
        loss = ((cem.readings(sigma) - target) ** 2).sum()
        cand = loss.detach().item()
        loss.backward()
        # LSP restores the last accepted weights while keeping the candidate gradient.
        if accepted is not None and (cand - accepted[0]) / max(cand, 1e-30) > 0.01:
            net.load_state_dict(accepted[1])
        else:
            accepted = (
                cand,
                {k: v.detach().clone() for k, v in net.state_dict().items()},
                sigma.detach(),
            )
        opt.step()
    return field(nodes, tri, accepted[2].cpu().numpy())
