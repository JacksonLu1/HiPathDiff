"""Offline checks for the paper figure inputs, independent of Graphviz and the network."""

import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np

from higgs.notepad_code import _higgs
from higgs.notepad_code._sbm import (
    MODEL, POLICIES, PROB, REFERENCE, ROOT, calculate, community_samples,
    connected_parts, digest, external, inputs, node_values, partition, topology,
)
from higgs.notepad_code.sbm_figures import check_axes, target_counts


class FigureInputs(unittest.TestCase):
    def test_frozen_groups(self):
        counts = {
            "planar": ((223, 2560), (263, 2511)),
            "sbm": ((262, 4314), (310, 3852)),
            "imdb_binary": ((550, 3674), (486, 3735)),
        }
        for dataset, (n, _, _) in POLICIES.items():
            with self.subTest(dataset=dataset):
                groups = inputs(dataset=dataset)
                self.assertEqual(list(groups), [REFERENCE, MODEL])
                ids = json.loads((ROOT / "data" / dataset / "splits.json").read_bytes())["test"]
                self.assertEqual([i for i, _ in groups[REFERENCE]], ids)
                self.assertEqual([i for i, _ in groups[MODEL]], list(range(n)))
                blocks, graphs, membership = community_samples(groups, dataset)
                self.assertEqual(len(graphs), 2 * n)
                for name, expected in zip((REFERENCE, MODEL), counts[dataset]):
                    self.assertEqual((len(blocks[name]), sum(map(len, blocks[name]))), expected)
                    flags = [r["pictured"] for r in membership if r["method"] == name]
                    self.assertEqual(flags, [1] * 5 + [0] * (expected[0] - 5))
                    self.assertTrue(all(nx.is_connected(g) for g in blocks[name]))
                if dataset == "sbm":
                    for method, key, n_vertices in [(REFERENCE, "missing", 4314), (MODEL, "0", 3852)]:
                        self.assertEqual(target_counts(blocks[method])["all_nodes"], {key: n_vertices})
                    for name, degree, upper in [(REFERENCE, 7, 4 / 9), (MODEL, 6, .5)]:
                        values = node_values(blocks[name])
                        self.assertEqual(np.median(values["Degree"]), degree)
                        self.assertAlmostEqual(np.median(values["Clustering"]), 1 / 3)
                        self.assertAlmostEqual(np.quantile(values["Clustering"], .75, method="nearest"), upper)
                        self.assertEqual(np.quantile(values["Eccentricity"], [.25, .5, .75]).tolist(), [2, 2, 3])
                        self.assertEqual(np.quantile(values["Degree"], PROB, method="nearest").shape, (100,))

    def test_eccentricity_is_block_local(self):
        g = nx.disjoint_union(nx.path_graph(3), nx.path_graph(2))
        groups = connected_parts({MODEL: [g]})
        self.assertEqual(len(groups[MODEL]), 2)
        v = node_values(groups[MODEL])
        self.assertEqual(sorted(v["Eccentricity"]), [1, 1, 1, 2, 2])
        self.assertEqual(sorted(v["Degree"]), sorted(d for _, d in g.degree()))
        self.assertEqual(np.count_nonzero(v["Clustering"]), 0)
        self.assertEqual([len(c) for c in partition(nx.empty_graph(3))], [1, 1, 1])

    def test_native_targets_are_not_imputed(self):
        source = [nx.path_graph(i) for i in range(1, 7)]
        nx.set_node_attributes(source[0], 42, "target")
        nx.set_node_attributes(source[5], 7, "target")
        before = [topology(c) for c in source]
        counts = target_counts(source)
        self.assertEqual(counts["sizes"], [1, 2, 3, 4, 5])
        self.assertEqual(counts["first_five"], {"42": 1, "missing": 14})
        self.assertEqual(counts["all_nodes"], {"42": 1, "missing": 14, "7": 6})
        self.assertEqual(before, [topology(c) for c in source])
        self.assertTrue(all(not nx.get_node_attributes(c, "target") for c in source[1:5]))

    def test_native_frames_and_legend(self):
        try:
            from matplotlib.figure import Figure
        except ImportError:
            self.skipTest("Optional plotting dependencies are not installed")
        axes = Figure().subplots(ncols=3)
        for ax, name in zip(axes, ("Degree", "Clustering", "Eccentricity")):
            ax.set(xlabel="Original Quantiles", ylabel="Sampled Quantiles", title=name)
            for label, color in [("HiGGs", "orange"), ("BTER", "green")]:
                ax.plot([1, 2], [1, 3], label=label, color=color)
                ax.scatter([1, 2], [1, 3], marker="x", color=color)
        axes[0].set(xscale="log", yscale="log")
        axes[1].legend(shadow=True)
        check_axes(axes, [MODEL, "HiGen"])
        self.assertEqual([t.get_text() for t in axes[1].get_legend().get_texts()], [MODEL, "HiGen"])
        axes[2].spines["top"].set_visible(False)
        with self.assertRaisesRegex(ValueError, "Incomplete frame"):
            check_axes(axes, [MODEL, "HiGen"])

    def test_dropped_metric_value_is_an_error(self):
        class MissingValue:
            @staticmethod
            def all_metric(parts, fn, largest_cc):
                return [fn(g, v) for g in parts for v in g][1:]

        with self.assertRaisesRegex(ValueError, "dropped"):
            calculate({MODEL: [nx.path_graph(4)]}, MissingValue)

    def test_bad_notebook_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / _higgs.LARGE
            p.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Unexpected notebook bytes"):
                _higgs.notebook(p.name, p.parent)

    def test_comparison_batch_integrity_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "generated.npz"
            a = np.array([[0, 1], [1, 0]], dtype=np.int8)
            np.savez(p, g0=a)
            with self.assertRaisesRegex(ValueError, "checksum"):
                external(p.parent, "0" * 64, count=1)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                external(p.parent, digest(p), count=2)
            self.assertEqual(external(p.parent, digest(p), count=1)[0][1].size(), 1)
            a[0, 1] = 0
            np.savez(p, g0=a)
            with self.assertRaisesRegex(ValueError, "Invalid adjacency"):
                external(p.parent, digest(p), count=1)


if __name__ == "__main__":
    unittest.main()
