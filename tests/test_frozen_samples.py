"""Reassemble the bundled graphs without redrawing any diffusion samples."""

import hashlib
import pickle
import unittest

import networkx as nx
import torch

from higgs.project import DATASETS, Project
from higgs.sampling import build_from_components


def unpack_components(graph):
    """Use H1 edges to recover the retained components and Glue edges to recover links."""
    # H1 originated as binary adjacency matrices. NetworkX retained their
    # weight=1 attributes. Glue subsequently inserted unweighted edges.
    intra = nx.Graph()
    intra.add_nodes_from(graph)
    intra.add_edges_from((i, j) for i, j, a in graph.edges(data=True) if "weight" in a)
    parts = sorted(sorted(c) for c in nx.connected_components(intra))
    owner = {node: index for index, part in enumerate(parts) for node in part}
    classes = nx.get_node_attributes(graph, "target")
    nodes = [torch.tensor([classes[v] for v in part], dtype=torch.long) for part in parts]
    adjacencies = [
        torch.tensor(nx.to_numpy_array(intra, nodelist=part), dtype=torch.long) for part in parts
    ]
    offsets = [{"start_ind": c[0], "end_ind": c[-1] + 1} for c in parts]
    # Only pairs that actually contributed edges can be recovered here.
    pairs = sorted(
        {(owner[i], owner[j]) for i, j, a in graph.edges(data=True) if "weight" not in a}
    )
    links = [
        nx.from_numpy_array(nx.to_numpy_array(graph, nodelist=parts[i] + parts[j], dtype=int))
        for i, j in pairs
    ]
    return nodes, adjacencies, links, offsets, classes, pairs


class FrozenAssemblyTest(unittest.TestCase):
    def test_round_trip(self):
        for name in DATASETS:
            project = Project(name)
            project.check_files("results")
            for i in range(len(project.splits["test"])):
                with self.subTest(dataset=name, index=i):
                    path = project.results / "samples" / f"sampled_graph_{i}.pkl"
                    frozen = path.read_bytes()
                    original = pickle.loads(frozen)
                    graph, _, audit = build_from_components(
                        *unpack_components(original), return_audit=True
                    )
                    self.assertEqual(audit["intra_h1_edges_changed"], 0)
                    self.assertEqual(audit["invalid_intra_added_edge_count"], 0)
                    exported = pickle.dumps(graph, protocol=5)
                    self.assertTrue(nx.utils.graphs_equal(original, graph))
                    self.assertEqual(
                        hashlib.sha256(exported).digest(), hashlib.sha256(frozen).digest()
                    )


if __name__ == "__main__":
    unittest.main()
