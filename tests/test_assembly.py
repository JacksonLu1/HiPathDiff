"""Check community routing and the serialized graph contract."""

import pickle
import unittest

import networkx as nx
import torch

from higgs.sampling import build_from_components


class AssemblyTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [torch.tensor([0, 0]), torch.tensor([0])]
        self.adj = [torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0]])]
        self.offsets = [{"start_ind": 0}, {"start_ind": 2}]
        self.classes = {i: 0 for i in range(3)}

    def assemble(self, links, pairs):
        return build_from_components(
            self.nodes,
            self.adj,
            links,
            self.offsets,
            self.classes,
            pairs,
            return_audit=True,
        )

    def test_assembly_with_glue(self):
        graph, largest, audit = self.assemble([nx.path_graph(3)], [(0, 1)])
        self.assertEqual(audit["glue_added_edge_count"], 1)
        self.assertEqual(audit["final_edges"], 2)
        self.assertEqual(audit["intra_h1_edges_changed"], 0)
        self.assertEqual(len(largest), 3)
        recovered = pickle.loads(pickle.dumps(graph, protocol=pickle.HIGHEST_PROTOCOL))
        self.assertTrue(nx.utils.graphs_equal(recovered, graph))
        self.assertEqual(set(graph.edges), {(0, 1), (1, 2)})
        self.assertEqual(nx.get_node_attributes(graph, "target"), self.classes)

    def test_edgeless_skeleton_keeps_every_community(self):
        graph, largest, audit = self.assemble([], [])
        self.assertEqual(len(graph), 3)
        self.assertEqual(set(largest), {0, 1})
        self.assertEqual(audit["final_components"], 2)
        self.assertEqual(audit["glue_added_edge_count"], 0)

    def test_missing_class_is_an_error(self):
        del self.classes[2]
        with self.assertRaisesRegex(RuntimeError, "Missing H1 category"):
            self.assemble([], [])


if __name__ == "__main__":
    unittest.main()
