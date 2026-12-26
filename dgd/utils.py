"""Sparse/dense graph conversion and permutation masks used by the diffusion models."""

import networkx as nx
import numpy as np
import torch
import torch_geometric.utils
from torch_geometric.utils import to_dense_adj, to_dense_batch


def get_intra_matrix(pos):
    """
    Generates a matrix of whether a node is
    in the same graph as another node

    args:
    - pos: torch.Tensor, (N1 + N2) boolean h1 identifiers, i.e. [0,0,0,0,...,1,1,1,1,1]

    returns:
    - keep_matrix: torch.Tensor, (N1+N2 x N1+N2) boolean for whether each pair of nodes are in the same h1 graph
    """
    pos_x = pos.repeat(pos.shape[0], 1)
    pos_y = pos.reshape(1, -1).t()
    pos_y = pos_y.repeat(1, pos_y.shape[0])

    keep_matrix = torch.eq(pos_x, pos_y)

    return keep_matrix


def to_networkx(node_list, adjacency_matrix):
    """
    Convert graphs to networkx graphs
    node_list: the nodes of a batch of nodes (bs x n)
    adjacency_matrix: the adjacency_matrix of the molecule (bs x n x n)
    """
    graph = nx.Graph()

    for i in range(len(node_list)):
        if node_list[i] == -1:
            continue
        graph.add_node(i, number=i, symbol=node_list[i], color_val=node_list[i])

    rows, cols = np.where(adjacency_matrix >= 1)
    edges = zip(rows.tolist(), cols.tolist())
    for edge in edges:
        edge_type = adjacency_matrix[edge[0]][edge[1]]
        graph.add_edge(edge[0], edge[1], color=float(edge_type), weight=3 * edge_type)

    return graph


def normalize(X, E, y, norm_values, norm_biases, node_mask):
    X = (X - norm_biases[0]) / norm_values[0]
    E = (E - norm_biases[1]) / norm_values[1]
    y = (y - norm_biases[2]) / norm_values[2]

    diag = torch.eye(E.shape[1], dtype=torch.bool).unsqueeze(0).expand(E.shape[0], -1, -1)
    E[diag] = 0

    return PlaceHolder(X=X, E=E, y=y).mask(node_mask)


def unnormalize(X, E, y, norm_values, norm_biases, node_mask, collapse=False):
    """
    X : node features
    E : edge features
    y : global features`
    norm_values : [norm value X, norm value E, norm value y]
    norm_biases : same order
    node_mask
    """
    X = X * norm_values[0] + norm_biases[0]
    E = E * norm_values[1] + norm_biases[1]
    y = y * norm_values[2] + norm_biases[2]

    return PlaceHolder(X=X, E=E, y=y).mask(node_mask, collapse)


def to_dense(x, edge_index, edge_attr, batch):
    X, node_mask = to_dense_batch(x=x, batch=batch)
    edge_index, edge_attr = torch_geometric.utils.remove_self_loops(edge_index, edge_attr)
    max_num_nodes = X.size(1)
    E = to_dense_adj(
        edge_index=edge_index, batch=batch, edge_attr=edge_attr, max_num_nodes=max_num_nodes
    )
    E = encode_no_edge(E)

    return PlaceHolder(X=X, E=E, y=None), node_mask


def encode_no_edge(E):
    assert len(E.shape) == 4
    if E.shape[-1] == 0:
        return E
    no_edge = torch.sum(E, dim=3) == 0
    first_elt = E[:, :, :, 0]
    first_elt[no_edge] = 1
    E[:, :, :, 0] = first_elt
    diag = torch.eye(E.shape[1], dtype=torch.bool).unsqueeze(0).expand(E.shape[0], -1, -1)
    E[diag] = 0
    return E


class PlaceHolder:
    def __init__(self, X, E, y):
        self.X = X
        self.E = E
        self.y = y

    def type_as(self, x: torch.Tensor):
        """Changes the device and dtype of X, E, y."""
        self.X = self.X.type_as(x)
        self.E = self.E.type_as(x)
        self.y = self.y.type_as(x)
        return self

    def check_sparse_to_dense(self, noisy_data):

        if str(noisy_data["X_t"].layout) == "torch.sparse_coo":
            noisy_data["X_t"] = noisy_data["X_t"].to_dense()
            noisy_data["E_t"] = noisy_data["E_t"].to_dense()

            self.return_sparse = True

        else:
            self.return_sparse = False

        return noisy_data

    def mask(self, node_mask, collapse=False):
        x_mask = node_mask.unsqueeze(-1)  # bs, n, 1
        e_mask1 = x_mask.unsqueeze(2)  # bs, n, 1, 1
        e_mask2 = x_mask.unsqueeze(1)  # bs, 1, n, 1

        if str(self.X.layout) == "torch.sparse_coo":
            self.X = self.X.to_dense()
            self.E = self.E.to_dense()
            return_sparse = True
        else:
            return_sparse = False

        if collapse:
            self.X = torch.argmax(self.X, dim=-1)
            self.E = torch.argmax(self.E, dim=-1)

            self.X[node_mask == 0] = -1
            self.E[(e_mask1 * e_mask2).squeeze(-1) == 0] = -1
        else:
            self.X = self.X * x_mask
            self.E = self.E * e_mask1 * e_mask2
            assert torch.allclose(self.E, torch.transpose(self.E, 1, 2))

            if return_sparse:
                self.X = self.X.to_sparse()
                self.E = self.E.to_sparse()
        return self
