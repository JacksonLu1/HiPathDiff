"""A slow, literal path enumeration serves as an independent reference."""

import unittest

import torch

from dgd.models.path_fusion import PathFusion
from higgs.project import DATASETS, Project


class TestFusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        self.x = torch.randn(2, 5, 64)
        self.e = torch.randn(2, 5, 5, 64)
        self.y = torch.randn(2, 64)
        self.mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
        self.adj = torch.zeros(2, 5, 5, dtype=torch.bool)
        for i, j in ((0, 1), (1, 3), (0, 2), (2, 3), (2, 4)):
            self.adj[:, i, j] = self.adj[:, j, i] = True
        self.valid = self.mask[:, :, None] & self.mask[:, None, :] & ~torch.eye(5, dtype=torch.bool)

    def literal(self, layer):
        edges = (self.e + self.e.transpose(1, 2)) / 2
        updates = torch.zeros_like(edges)
        for b, node_mask in enumerate(self.mask):
            ids = node_mask.nonzero().view(-1).tolist()
            for i in ids:
                for j in ids:
                    if i == j:
                        continue
                    middle = [k for k in ids if k != i and k != j]
                    q = edges.new_zeros(64)
                    for k in middle:
                        for a, c in ((i, j), (j, i)):
                            q += (
                                layer.left(edges[b, a, k]).tanh()
                                * layer.right(edges[b, k, c]).tanh()
                            )
                    q /= 2 * max(len(middle), 1)
                    features = []
                    if layer.two_edges:
                        for k in middle:
                            if self.adj[b, i, k] and self.adj[b, k, j]:
                                nodes = layer.node_proj(
                                    torch.cat([self.x[b, i], self.x[b, k], self.x[b, j]])
                                )
                                path = layer.edge_proj(torch.cat([edges[b, i, k], edges[b, k, j]]))
                                features.append(torch.cat([nodes, path, q]))
                    elif self.adj[b, i, j]:
                        nodes = layer.node_proj(torch.cat([self.x[b, i], self.x[b, j]]))
                        features.append(torch.cat([nodes, edges[b, i, j], q]))
                    if not features:
                        features.append(torch.cat([torch.zeros_like(q), torch.zeros_like(q), q]))
                    updates[b, i, j] = (
                        layer.mlp(torch.stack(features)).mean(0) * layer.gate(self.y[b]).sigmoid()
                    )
        result = self.e + (updates + updates.transpose(1, 2)) / 2
        return result.masked_fill(~self.valid[..., None], 0)

    @torch.no_grad()
    def test_all_presets(self):
        for ds in DATASETS:
            with self.subTest(dataset=ds):
                layer = PathFusion(64, 64, 64, **Project(ds).cfg.fusion)
                # Zero initialization makes the residual exactly the identity.
                _, actual = layer(self.x, self.e, self.y, self.mask, self.adj)
                torch.testing.assert_close(actual, self.e.masked_fill(~self.valid[..., None], 0))
                layer.mlp[-1].reset_parameters()
                layer.gate.reset_parameters()
                layer.mask_elements = 1
                layer.chunk_paths = 1
                x, actual = layer(self.x, self.e, self.y, self.mask, self.adj)
                self.assertIs(x, self.x)
                torch.testing.assert_close(actual, self.literal(layer), rtol=2e-5, atol=1e-6)

    def test_two_node_fallback(self):
        layer = PathFusion(64, 64, 64, **Project("sbm").cfg.fusion)
        valid = self.valid[:, :2, :2]
        q = layer.two_hop_mean(self.e[:, :2, :2], self.mask[:, :2], valid)
        self.assertEqual(q.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
