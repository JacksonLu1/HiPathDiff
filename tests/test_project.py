import unittest

import networkx as nx
import numpy as np

from higgs.metrics import descriptors, graph_stats, mmd, normalize
from higgs.project import DATASETS, Project


class TestProject(unittest.TestCase):
    def test_presets(self):
        facts = {
            "sbm": (2, 128, 32, 40, 5000, 8, "two_step", 64, "silu", 2629),
            "planar": (2, 128, 32, 40, 500, 4, "two_step", 128, "gelu", 289),
            "imdb_binary": (1, 640, 160, 200, 1000, 32, "adjacent", 64, "silu", 949),
        }
        for name in DATASETS:
            p = Project(name)
            c = p.cfg
            value = (
                c.dataset.resolution,
                *(len(p.splits[s]) for s in ("train", "val", "test")),
                c.train.n_epochs,
                c.train.batch_size,
                c.fusion.path,
                c.fusion.hidden_dim,
                c.fusion.activation,
                p.manifest["checkpoints"]["h1.pt"]["epoch"],
            )
            self.assertEqual(value, facts[name])
            self.assertEqual(
                [p.stage_config(s).model.diffusion_steps for s in ("h2", "h1", "glue")],
                [100, 100, 400],
            )
            self.assertEqual(p.stage_config("h1").model.hog_rw.rw_depth, 4)

    def test_component_policies(self):
        g = nx.disjoint_union(nx.path_graph(4), nx.path_graph(2))
        self.assertEqual(len(normalize(g, "full")), 6)
        self.assertEqual(len(normalize(g, "largest_connected_component")), 4)
        self.assertEqual(graph_stats(g, "Real", 1, 2, 0)["Diameter"], 3)
        self.assertEqual(graph_stats(nx.empty_graph(1), "Generated", 0, 1, 0)["NC"], 1)
        self.assertEqual(descriptors([g])["Eccentricity"][0].sum(), 16)

    def test_histograms(self):
        g = nx.cycle_graph(5)
        desc = descriptors([g])
        self.assertGreater(np.count_nonzero(desc["Spectre"][0]), 1)
        for metric, hist in desc.items():
            self.assertAlmostEqual(mmd(hist, hist, metric), 0.0)


if __name__ == "__main__":
    unittest.main()
