"""Fuse path information into the final hidden edges before prediction."""

import torch

from dgd import utils
from dgd.models.path_fusion import PathFusion
from dgd.models.transformer_model import GraphTransformer


class PathGraphTransformer(GraphTransformer):
    def __init__(self, *args, fusion, **kwargs):
        super().__init__(*args, **kwargs)
        dims = kwargs["hidden_dims"]
        self.two_hop_edge = PathFusion(dims["dx"], dims["de"], dims["dy"], **fusion)

    def forward(self, X, E, y, node_mask, adjacency=None):
        # Same forward as the base transformer, plus one hidden-edge residual.
        bs, n = X.shape[:2]
        diag_mask = ~torch.eye(n, device=E.device, dtype=torch.bool)
        diag_mask = diag_mask[None, :, :, None].expand(bs, -1, -1, -1)
        X_to_out = X[..., : self.out_dim_X]
        E_to_out = E[..., : self.out_dim_E]
        y_to_out = y[..., : self.out_dim_y]
        new_E = self.mlp_in_E(E)
        new_E = (new_E + new_E.transpose(1, 2)) / 2
        after_in = utils.PlaceHolder(X=self.mlp_in_X(X), E=new_E, y=self.mlp_in_y(y)).mask(
            node_mask
        )
        X, E, y = after_in.X, after_in.E, after_in.y
        for layer in self.tf_layers:
            X, E, y = layer(X, E, y, node_mask)
        X, E = self.two_hop_edge(X, E, y, node_mask, adjacency)
        X = self.mlp_out_X(X)
        E = self.mlp_out_E(E)
        y = self.mlp_out_y(y)
        X = X + X_to_out
        E = (E + E_to_out) * diag_mask
        y = y + y_to_out
        E = 1 / 2 * (E + E.transpose(1, 2))
        return utils.PlaceHolder(X=X, E=E, y=y).mask(node_mask)
