import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from eit_benchmark.common import CEM, absolute, best_homogeneous, disk_mesh, field
from eit_benchmark.common.nodal import CEMReadings


def block(cin, cout, norm=True):
    """Conv1d(cin, cout, 1) [+ BatchNorm1d] + ReLU: a per-element linear layer, shared over all elements."""
    return nn.Sequential(
        nn.Conv1d(cin, cout, 1), *([nn.BatchNorm1d(cout)] if norm else []), nn.ReLU(inplace=True)
    )


def pcfc(h, knn):
    """Proximity coordinate feature compression (Fig. 3, Eq. 2): h (1, C, n), knn (n, N) indices of the N nearest
    elements -> channel-wise maximum over them (symmetric, order-independent, no parameters)."""
    return h[0][:, knn].amax(dim=2).unsqueeze(0)


class MREITModule(nn.Module):
    """Fig. 2 (unsupervised mode, C = 2) with the Feature Fusion Block of Fig. 3."""

    def __init__(self, cin=2, norm=True):
        super().__init__()
        self.enc = nn.Sequential(block(cin, 64, norm), block(64, 128, norm))
        self.fuse = nn.ModuleList(
            [nn.Sequential(block(c + 2, 256, norm), block(256, 256, norm)) for c in (128, 256, 256)]
        )
        self.dec = nn.Sequential(
            block(384, 256, norm),
            block(256, 128, norm),
            block(128, 64, norm),
            block(64, 16, norm),
            nn.Conv1d(16, 1, 1),
        )
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)  # start = homogeneous sigma_hom

    def forward(self, xy, knn):
        """xy (1, 2, n) normalised centroids, knn (n, N) -> raw output (n,)."""
        h = self.enc(xy)
        f = h
        for layer in self.fuse:  # PCFC -> concat (x, y) -> Conv1d 256 -> Conv1d 256
            f = layer(torch.cat([pcfc(f, knn), xy], 1))
        return self.dec(torch.cat([h, f], 1))[0, 0]


def normalise(c, lo, hi):
    """Eq. (8): (2 (x - x_min) / (x_max - x_min) - 1, ...), with the domain bounding box (same for every mesh)."""
    return 2 * (c - lo) / (hi - lo) - 1


def knn_index(c, N):
    """Indices of the N nearest element centroids (the element itself included)."""
    return cKDTree(c).query(c, k=N)[1].astype(np.int64)


def centroids(nodes, tri):
    return nodes[tri].mean(1)


def reconstruct(frame):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2024)
    net = MREITModule(norm=True).to(dev).train()
    _, V, _ = absolute(frame)
    target = torch.tensor(V, dtype=torch.float64, device=dev)
    p, R = frame["nodes"], frame["R"]
    arc = np.mean([sum(np.linalg.norm(p[a] - p[b]) for a, b in e) for e in frame["el"]])
    width = 2 * R * np.sin(arc / (2 * R))
    s_hom = None
    for ne, nb, k, steps in [(636, 52, 16, 200), (5696, 156, 48, 50)]:
        nodes, tri, el = disk_mesh(ne, nb, R, el_width=width)
        cem = CEM(nodes, tri, el, frame["z"], frame["C"], frame["M"])
        if s_hom is None:
            s_hom = best_homogeneous(cem, V, ne)
        centers = centroids(nodes, tri)
        xy = torch.tensor(normalise(centers, -R, R).T[None], dtype=torch.float32, device=dev)
        knn = torch.tensor(knn_index(centers, k), device=dev)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            sigma = 2 * s_hom * torch.sigmoid(net(xy, knn))
            loss = ((CEMReadings.apply(sigma, cem) - target) ** 2).sum()
            loss.backward()
            opt.step()
    with torch.no_grad():
        sigma = 2 * s_hom * torch.sigmoid(net(xy, knn))
    return field(nodes, tri, sigma.double().cpu().numpy())
