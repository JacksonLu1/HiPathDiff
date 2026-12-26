"""Path-aware edge residual applied after the final Graph Transformer block."""

import torch
from torch import nn


class PathFusion(nn.Module):
    """Pool ordered i-k-j paths or use the current adjacent pair.

    All valid non-diagonal pair states contribute to the independent
    double-projection message. Only the other two branches use adjacency.
    """

    mask_elements = 2**21
    chunk_paths = 32768

    def __init__(self, node_dim, edge_dim, global_dim, path, channels, hidden_dim, activation):
        super().__init__()
        if path not in {"adjacent", "two_step"}:
            raise ValueError(f"Unsupported path type {path!r}")
        if (node_dim, edge_dim, global_dim, channels) != (64, 64, 64, 64):
            raise ValueError("X, E, y and the two-hop term must each have 64 channels")
        self.channels = channels
        self.two_edges = path == "two_step"
        # Keep the training-time initialization order, including RNG consumption.
        self.left = nn.Linear(64, 64)
        self.right = nn.Linear(64, 64)
        self.node_proj = nn.Linear(192 if self.two_edges else 128, 64)
        if self.two_edges:
            self.edge_proj = nn.Linear(128, 64)
        nonlinearity = {"silu": nn.SiLU, "gelu": nn.GELU}[activation]
        self.mlp = nn.Sequential(
            nn.Linear(192, hidden_dim), nonlinearity(), nn.Linear(hidden_dim, 64)
        )
        self.gate = nn.Linear(64, 1)
        for layer in (self.mlp[-1], self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def two_hop_mean(self, edges, node_mask, valid):
        batch, n = node_mask.shape
        clean = edges.masked_fill(~valid[..., None], 0)
        clean = (clean + clean.transpose(1, 2)) * 0.5
        left = self.left(clean).tanh().masked_fill(~valid[..., None], 0)
        right = self.right(clean).tanh().masked_fill(~valid[..., None], 0)
        left = left.permute(0, 3, 1, 2).reshape(batch * self.channels, n, n)
        right = right.permute(0, 3, 1, 2).reshape(batch * self.channels, n, n)
        # Keep reductions finite with mixed precision; float64 remains float64.
        with torch.autocast(device_type=edges.device.type, enabled=False):
            dtype = torch.float64 if edges.dtype == torch.float64 else torch.float32
            messages = torch.bmm(left.to(dtype), right.to(dtype))
        messages = messages.reshape(batch, self.channels, n, n).permute(0, 2, 3, 1)
        normalizer = (node_mask.sum(-1).to(messages.dtype) - 2).clamp_min(1)
        messages = messages / normalizer[:, None, None, None]
        messages = ((messages + messages.transpose(1, 2)) * 0.5).to(edges.dtype)
        return messages.masked_fill(~valid[..., None], 0)

    def _adjacent(self, x, e, q, adj):
        n = x.shape[1]
        pair_x = torch.cat(
            (x[:, :, None].expand(-1, -1, n, -1), x[:, None, :].expand(-1, n, -1, -1)), dim=-1
        )
        missing = ~adj[..., None]
        # Mask after the affine map so the bias cannot leak into missing slots.
        z = self.node_proj(pair_x).masked_fill(missing, 0)
        edge = e.masked_fill(missing, 0)
        return self.mlp(torch.cat((z, edge, q), dim=-1))

    def _path_mlp(self, x, e, q, b, i, j, k):
        z = self.node_proj(torch.cat((x[b, i], x[b, k], x[b, j]), dim=-1))
        edge = self.edge_proj(torch.cat((e[b, i, k], e[b, k, j]), dim=-1))
        return self.mlp(torch.cat((z, edge, q[b, i, j]), dim=-1))

    def _two_step(self, x, e, q, adj, pairs):
        batch, n = x.shape[:2]
        # Materialize boolean endpoint/middle masks in tiles only. No dense
        # [B,N,N,N,192] feature tensor. Keep the original endpoint ordering.
        stride = max(1, self.mask_elements // max(1, batch * n * n))
        tiles = []
        for start in range(0, n, stride):
            end = min(n, start + stride)
            # The last axis is k. nonzero returns sorted (b,i,j,k) entries.
            valid = (
                adj[:, start:end, None, :]
                & adj.transpose(1, 2)[:, None, :, :]
                & pairs[:, start:end, :, None]
            )
            b, i, j, k = valid.nonzero(as_tuple=True)
            i = i + start
            qt = q[:, start:end]
            zeros = torch.zeros_like(qt)
            fallback = self.mlp(torch.cat((zeros, zeros, qt), dim=-1))
            if not b.numel():
                tiles.append(fallback)
                continue
            chunks = []
            for offset in range(0, b.numel(), self.chunk_paths):
                s = slice(offset, offset + self.chunk_paths)
                chunks.append(self._path_mlp(x, e, q, b[s], i[s], j[s], k[s]))
            values = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            counts = valid.sum(-1)
            # Every row of values has passed through BOTH affine layers. Reduce
            # contiguous actual paths of the same ordered (b,i,j), never over j.
            acc = values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
            total = torch.segment_reduce(acc, "sum", lengths=counts.flatten(), unsafe=True)
            mean = total.view_as(qt) / counts.clamp_min(1)[..., None].to(acc.dtype)
            tiles.append(torch.where(counts[..., None] > 0, mean.to(fallback.dtype), fallback))
        return torch.cat(tiles, dim=1)

    def forward(self, nodes, edges, graph, node_mask, adjacency):
        batch, n = nodes.shape[:2]
        if (
            node_mask.dtype != torch.bool
            or node_mask.shape != (batch, n)
            or adjacency is None
            or adjacency.dtype != torch.bool
            or adjacency.shape != (batch, n, n)
        ):
            raise ValueError("Expected boolean node mask and current noisy adjacency")
        if n == 0:
            return nodes, edges
        pairs = (
            node_mask[:, :, None]
            & node_mask[:, None, :]
            & ~torch.eye(n, device=nodes.device, dtype=torch.bool)[None]
        )
        adj = adjacency & pairs
        e = edges.masked_fill(~pairs[..., None], 0)
        e = (e + e.transpose(1, 2)) * 0.5
        q = self.two_hop_mean(edges, node_mask, pairs)
        if self.two_edges:
            update = self._two_step(nodes, e, q, adj, pairs)
        else:
            update = self._adjacent(nodes, e, q, adj)
        alpha = self.gate(graph).sigmoid()[:, None, None, :]
        delta = alpha * update
        out = edges + (delta + delta.transpose(1, 2)) * 0.5
        return nodes, out.masked_fill(~pairs[..., None], 0)
