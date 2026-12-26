"""Construct the three denoisers from configuration and training-only priors."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader

from dgd import imdb, utils
from dgd.diffusion.beta_diffusion_utils import fixed_h2_condition
from dgd.diffusion.distributions import DistributionNodes
from dgd.diffusion.extra_features import DummyExtraFeatures, ExtraFeatures
from dgd.diffusion_model_beta_h1 import ConditionalGraphBetaDiffusionH1
from dgd.diffusion_model_beta_h2 import ConditionalGraphBetaDiffusionH2
from dgd.diffusion_model_discrete import DiscreteDenoisingDiffusion
from dgd.metrics.abstract_metrics import TrainAbstractMetricsDiscrete
from higgs.project import require, sha256


def state_hash(state):
    """Hash tensor names, dtypes, shapes and bytes independently of serialization."""
    h = hashlib.sha256()
    for name, x in sorted(state.items()):
        for data in (
            name.encode(),
            str(x.dtype).encode(),
            str(tuple(x.shape)).encode(),
            x.detach().cpu().contiguous().numpy().tobytes(),
        ):
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)
    return h.hexdigest()


def load_cache(project, stage, split):
    # Trusted local PyG data tuples. Verify SHA256SUMS before deserialization.
    data, slices = torch.load(project.cache(stage, split), map_location="cpu", weights_only=False)
    dataset = InMemoryDataset(root=None)
    dataset.data, dataset.slices = data, slices
    require(len(dataset) > 0 and len(dataset) == data.y.size(0), "Invalid cached graph count")
    if project.name != "sbm":
        ids = set(data.source_graph_id.view(-1).tolist())
        require(ids <= set(project.splits[split]), "Cache contains graphs from a different split")
        if stage == "h2":
            require(
                ids == set(project.splits[split]) and len(ids) == len(dataset),
                "Missing graph skeletons",
            )
    if stage == "h2" and project.name == "sbm":
        data.y = fixed_h2_condition(data.y.size(-1)).type_as(data.y).expand_as(data.y).clone()
    if stage == "glue":
        require(bool(((data.pos == 0) | (data.pos == 1)).all()), "Invalid pair membership")
        data.pos = data.pos.bool()
        index = project.cfg.sampling.interface.glue_present_class_index
        require(bool((data.y[:, index] == 1).all()), "Unexpected Glue class")
    return dataset


def loaders(project, stage):
    return {
        split: DataLoader(
            load_cache(project, stage, split),
            batch_size=project.cfg.train.batch_size,
            shuffle=split == "train",
            num_workers=project.cfg.train.num_workers,
        )
        for split in ("train", "val")
    }


def dataset_info(project, stage):
    info = SimpleNamespace(**project.priors[stage])
    for field, dtype in info.dtypes.items():
        setattr(info, field, torch.tensor(getattr(info, field), dtype=getattr(torch, dtype)))
    info.nodes_dist = DistributionNodes(info.n_nodes)
    return info


def _check_sbm_priors(train, info, extra, domain):
    """Replay the original shuffled training passes before initializing SBM.

    Traversing this loader also preserves the initialization RNG state. No
    validation or test example contributes to the fitted distributions.
    """
    sizes = torch.zeros(info.max_n_nodes + 1)
    for batch in train:
        counts = torch.bincount(batch.batch)
        sizes += torch.bincount(counts, minlength=len(sizes))
    nodes = torch.zeros(next(iter(train)).x.shape[1])
    for batch in train:
        nodes += batch.x.sum(0)
    edges = torch.zeros(next(iter(train)).edge_attr.shape[1])
    for batch in train:
        ns = torch.bincount(batch.batch)
        edges[0] += (ns * (ns - 1)).sum() - batch.edge_index.shape[1]
        edges[1:] += batch.edge_attr.sum(0)[1:]
    for stats, prior in ((sizes, info.n_nodes), (nodes, info.node_types), (edges, info.edge_types)):
        require(torch.allclose(stats / stats.sum(), prior), "SBM training prior differs")
    one = next(iter(train))
    dense, mask = utils.to_dense(one.x, one.edge_index, one.edge_attr, one.batch)
    sample = {"X_t": dense.X, "E_t": dense.E, "y_t": one.y, "node_mask": mask}
    a, b = extra(sample, one.pos), domain(sample)
    for key, raw in (("X", one.x), ("E", one.edge_attr), ("y", one.y)):
        dim = raw.size(1) + int(key == "y") + getattr(a, key).size(-1) + getattr(b, key).size(-1)
        require(dim == info.input_dims[key], f"Bad SBM input width for {key}")


def build_model(project, stage, *, cfg=None, training_loader=None):
    """Build from scratch. No pretrained state is read here."""
    if cfg is None:
        cfg = project.stage_config(stage)
    info = dataset_info(project, stage)
    extra = (
        ExtraFeatures(cfg.model.extra_features, dataset_info=info)
        if cfg.model.extra_features
        else DummyExtraFeatures()
    )
    domain = DummyExtraFeatures()
    if project.name == "sbm" and training_loader is not None:
        _check_sbm_priors(training_loader, info, extra, domain)
    factory = {
        "h1": ConditionalGraphBetaDiffusionH1,
        "h2": ConditionalGraphBetaDiffusionH2,
        "glue": DiscreteDenoisingDiffusion,
    }[stage]
    if project.name == "imdb_binary":
        factory = imdb.model_class(stage)
    return factory(
        cfg=cfg,
        dataset_infos=info,
        train_metrics=TrainAbstractMetricsDiscrete(),
        sampling_metrics=None,
        visualization_tools=None,
        extra_features=extra,
        domain_features=domain,
    )


def read_weights(project, stage, path=None):
    path = Path(path) if path else project.models / f"{stage}.pt"
    card = None
    if path.resolve().parent == project.models.resolve():
        card = project.manifest["checkpoints"][path.name]
        require(sha256(path) == card["file_sha256"], f"Corrupt model file {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state.get("format_version") == 1
        and state["dataset"] == project.name
        and state["stage"] == stage,
        f"Model identity mismatch for {path}",
    )
    require(
        state["hierarchy_sha256"] == project.cfg.hierarchy_sha256,
        "Checkpoint belongs to a different split",
    )
    if stage == "h1":
        require(state["fusion"] == dict(project.cfg.fusion), "Path configuration mismatch")
    if card:
        require(
            card["epoch"] == state["epoch"]
            and card["global_step"] == state["global_step"]
            and card["state_dict_sha256"] == state_hash(state["state_dict"]),
            "Model content mismatch",
        )
    return state


def restore_model(project, stage, path=None, *, weights=None):
    if weights is None:
        weights = read_weights(project, stage, path)
    model = build_model(project, stage)
    model.load_state_dict(weights["state_dict"], strict=True)
    require(
        int(model.T) == project.stage_config(stage).model.diffusion_steps, "Diffusion step mismatch"
    )
    model.eval()
    model.freeze()
    return model
