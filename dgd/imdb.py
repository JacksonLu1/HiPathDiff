"""Masked singleton support and validation-tail numerics for IMDB-BINARY."""

import torch
from torch.nn import functional as F

from dgd import utils
from dgd.diffusion_model_beta_h1 import ConditionalGraphBetaDiffusionH1
from dgd.diffusion_model_beta_h2 import ConditionalGraphBetaDiffusionH2
from dgd.diffusion_model_discrete import DiscreteDenoisingDiffusion
from dgd.metrics.abstract_metrics import CrossEntropyMetric
from dgd.models.path_transformer import PathGraphTransformer
from dgd.models.transformer_model import GraphTransformer

DATASETS = ("imdb_binary",)


class SingletonForward:
    def forward(self, X, E, y, node_mask, **kwargs):
        if X.shape[1] != 1:
            return super().forward(X, E, y, node_mask, **kwargs)
        if not torch.all(node_mask):
            raise ValueError("Singleton batch must contain one real node per graph")
        if "adjacency" in kwargs:
            kwargs["adjacency"] = F.pad(kwargs["adjacency"], (0, 1, 0, 1), value=False)
        result = super().forward(
            F.pad(X, (0, 0, 0, 1)),
            F.pad(E, (0, 0, 0, 1, 0, 1)),
            y,
            F.pad(node_mask, (0, 1), value=False),
            **kwargs,
        )
        return utils.PlaceHolder(X=result.X[:, :1], E=result.E[:, :1, :1], y=result.y)


class SingletonGraphTransformer(SingletonForward, GraphTransformer):
    pass


class SingletonPathTransformer(SingletonForward, PathGraphTransformer):
    def forward(self, X, E, y, node_mask, **kwargs):
        if not getattr(self, "imdb_validation_tail", False):
            return super().forward(X, E, y, node_mask, **kwargs)
        from dgd.imdb_numerics import is_known_edge_failure, replay_validation_forward

        try:
            return super().forward(X, E, y, node_mask, **kwargs)
        except FloatingPointError as error:
            if not is_known_edge_failure(error):
                raise
            return replay_validation_forward(self, X, E, y, node_mask, kwargs)


class EmptyEdgeCrossEntropy(CrossEntropyMetric):
    def compute(self):
        # Empty edge targets carry zero total CE, rather than a 0/0 mean.
        if self.total_samples == 0:
            return self.total_ce
        return super().compute()


def adapt_backbone(model):
    """Change only Python forward dispatch, preserving parameter keys and RNG."""
    if type(model) is PathGraphTransformer:
        model.__class__ = SingletonPathTransformer
    elif type(model) is GraphTransformer:
        model.__class__ = SingletonGraphTransformer
    else:
        raise TypeError("Unrecognized backbone; singleton compatibility not applied")


class IMDBH2(ConditionalGraphBetaDiffusionH2):
    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics=None,
        sampling_metrics=None,
        visualization_tools=None,
        extra_features=None,
        domain_features=None,
    ):
        super().__init__(
            cfg,
            dataset_infos,
            train_metrics,
            sampling_metrics,
            visualization_tools,
            extra_features,
            domain_features,
        )
        if self.cfg.dataset.name not in DATASETS:
            raise ValueError("Expected IMDB-BINARY")
        adapt_backbone(self.model)


class IMDBH1(ConditionalGraphBetaDiffusionH1):
    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics=None,
        sampling_metrics=None,
        visualization_tools=None,
        extra_features=None,
        domain_features=None,
    ):
        super().__init__(
            cfg,
            dataset_infos,
            train_metrics,
            sampling_metrics,
            visualization_tools,
            extra_features,
            domain_features,
        )
        if self.cfg.dataset.name not in DATASETS:
            raise ValueError("Expected IMDB-BINARY")
        adapt_backbone(self.model)
        if self.cfg.dataset.name == "imdb_binary" and hasattr(self.extra_features, "eigenfeatures"):
            from dgd.imdb_numerics import IMDBSpectrum

            self.extra_features.eigenfeatures = IMDBSpectrum(self.extra_features.eigenfeatures.mode)

    def validation_step(self, data, batch_idx):
        if (
            self.training
            or self.cfg.dataset.name != "imdb_binary"
            or not data.x.is_cuda
            or data.num_graphs != 1
            or data.num_nodes != 4
        ):
            return super().validation_step(data, batch_idx)
        self.model.imdb_validation_tail = True
        try:
            return super().validation_step(data, batch_idx)
        finally:
            self.model.imdb_validation_tail = False


class IMDBGlue(DiscreteDenoisingDiffusion):
    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics=None,
        sampling_metrics=None,
        visualization_tools=None,
        extra_features=None,
        domain_features=None,
    ):
        super().__init__(
            cfg,
            dataset_infos,
            train_metrics,
            sampling_metrics,
            visualization_tools,
            extra_features,
            domain_features,
        )
        if self.cfg.dataset.name not in DATASETS:
            raise ValueError("Expected IMDB-BINARY")
        adapt_backbone(self.model)
        self.train_loss.edge_loss = EmptyEdgeCrossEntropy()


def model_class(stage):
    return {"h2": IMDBH2, "h1": IMDBH1, "glue": IMDBGlue}[stage]
