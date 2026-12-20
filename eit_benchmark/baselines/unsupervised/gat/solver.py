"""GraphEIT GAT with sparse four-head attention on triangle edges."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eit_benchmark.common import best_homogeneous
from eit_benchmark.common.nodal import NodalProblem


def mesh_edge_index(n_nodes, triangles, self_loops=True):
    t = np.asarray(triangles, dtype=np.int64)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])  # undirected
    if self_loops:
        loops = np.arange(n_nodes)[:, None].repeat(2, 1)
        e = np.concatenate([e, loops])
    return torch.as_tensor(e.T.copy())  # 2 x E, row 0 = source


class GATConvTorch(nn.Module):
    def __init__(self, in_features, channels, heads, edge_index, concat=True, bias=True):
        super().__init__()
        self.heads, self.channels, self.concat = heads, channels, concat
        self.lin = nn.Linear(in_features, heads * channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, channels))
        out = heads * channels if concat else channels
        self.bias = nn.Parameter(torch.zeros(out)) if bias else None
        self.register_buffer("src", edge_index[0].clone())
        self.register_buffer("dst", edge_index[1].clone())
        for p in (self.lin.weight, self.att_src, self.att_dst):  # PyG uses glorot
            a = math.sqrt(6.0 / (p.size(-2) + p.size(-1)))
            nn.init.uniform_(p, -a, a)

    def forward(self, x):
        n, H, C = x.shape[0], self.heads, self.channels
        h = self.lin(x).view(n, H, C)
        a_s = (h * self.att_src).sum(-1)  # n x H
        a_d = (h * self.att_dst).sum(-1)
        e = F.leaky_relu(a_s[self.src] + a_d[self.dst], 0.2)  # E x H
        e_max = torch.full((n, H), -torch.inf, dtype=e.dtype, device=e.device).scatter_reduce(
            0, self.dst[:, None].expand(-1, H), e, reduce="amax", include_self=True
        )
        w = torch.exp(e - e_max[self.dst])
        denom = torch.zeros(n, H, dtype=e.dtype, device=e.device).index_add_(0, self.dst, w)
        alpha = w / denom[self.dst]
        out = torch.zeros(n, H, C, dtype=h.dtype, device=h.device).index_add_(
            0, self.dst, h[self.src] * alpha[..., None]
        )
        out = (
            out.reshape(n, H * C) if self.concat else out.mean(1)
        )  # PyG: concat=False -> head mean
        return out if self.bias is None else out + self.bias


class GraphEITGAT(nn.Module):
    def __init__(
        self,
        coordinates,
        triangles,
        m=128,
        s=0.5,
        heads=4,
        channels=32,
        blocks=3,
        mlp_width=256,
        block_width=256,
    ):
        super().__init__()
        coords = torch.as_tensor(coordinates, dtype=torch.get_default_dtype())
        self.register_buffer("coordinates", coords)
        self.register_buffer("B", torch.randn(m, coords.shape[1]) * s)
        ei = mesh_edge_index(len(coords), triangles)
        layers, width = [], 2 * m
        for k in range(blocks):
            out = 1 if k == blocks - 1 else block_width
            gnn = GATConvTorch(width, channels, heads, ei)
            layers.append(
                nn.ModuleDict(
                    dict(
                        gnn=gnn,
                        mlp=nn.Sequential(
                            nn.Linear(heads * channels, mlp_width),
                            nn.ReLU(),
                            nn.Linear(mlp_width, out),
                        ),
                    )
                )
            )
            width = out
        self.blocks = nn.ModuleList(layers)

    def forward(self):
        enc = 2 * math.pi * self.coordinates @ self.B.T
        x = torch.cat([torch.cos(enc), torch.sin(enc)], dim=1)
        for blk in self.blocks:
            x = blk["mlp"](F.gelu(blk["gnn"](x)))
        return torch.sigmoid(x).squeeze(1)


def reconstruct(frame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = NodalProblem(frame, device)
    torch.manual_seed(2024)
    model = GraphEITGAT(frame["unit"], frame["tri"]).to(device)
    hom = best_homogeneous(p.cem, p.target.cpu().numpy(), len(frame["tri"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    previous = None
    for step in range(2000):
        optimizer.zero_grad(set_to_none=True)
        sigma = 2 * hom * model().double()
        loss = p.residual(sigma).square().sum() + 1e-3 * p.tv(sigma)
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite GAT objective")
        if previous is not None and (value - previous) / max(value, 1e-30) > 0.01:
            break
        previous, accepted = value, sigma.detach().clone()
        loss.backward()
        optimizer.step()
    return p.result(accepted)
