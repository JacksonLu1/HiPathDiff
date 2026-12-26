"""Dataset presets, frozen input identities and output directories."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("sbm", "planar", "imdb_binary")
LEVELS = {"h2": 2, "h1": 1, "glue": 1.5}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def new_run(dataset, operation, output=None):
    if output is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = ROOT / "runs" / dataset / (operation + "_" + timestamp)
    out = Path(output).resolve()
    for name in ("configs", "data", "results", "saved_models", "higgs", "dgd", ".git"):
        require(not out.is_relative_to(ROOT / name), f"Protected project folder: {out}")
    out.mkdir(parents=True, exist_ok=False)
    return out


class Project:
    """All inputs resolve from the checkout, independent of the current directory."""

    def __init__(self, dataset):
        require(dataset in DATASETS, f"Unknown dataset {dataset}")
        self.name = dataset
        self.cfg = OmegaConf.load(ROOT / "configs" / f"{dataset}.yaml")
        self.data = ROOT / "data" / dataset
        self.models = ROOT / "saved_models" / dataset
        self.results = ROOT / "results" / dataset
        self.manifest = read_json(self.models / "manifest.json")
        self.hierarchy = read_json(self.data / "hierarchy.json")
        self.splits = read_json(self.data / "splits.json")
        self.priors = read_json(self.data / "priors.json")
        require(self.name == self.cfg.dataset.name == self.manifest["dataset"], "Dataset mismatch")
        require(
            self.cfg.hierarchy_sha256
            == self.manifest["hierarchy_sha256"]
            == sha256(self.data / "hierarchy.json"),
            "Hierarchy checksum mismatch",
        )
        reference = self.hierarchy["raw_graph_ids" if dataset == "sbm" else "splits"]
        require(self.splits == reference, "Whole-graph split differs from the frozen hierarchy")
        ids = [i for group in ("train", "val", "test") for i in self.splits[group]]
        require(sorted(ids) == list(range(len(ids))), "Missing or overlapping graph IDs")
        require(
            len(self.splits["test"]) == self.cfg.sampling.samples_to_generate, "Test count mismatch"
        )
        if dataset == "sbm":
            author = read_json(self.data / "author_split.json")
            require(author["raw_graph_ids"] == reference, "Source split mismatch")
            resolution = self.hierarchy["resolution"]
            seeds = author
        else:
            seeds = self.hierarchy["settings"]
            resolution = seeds["resolution"]
        require(
            resolution == self.cfg.dataset.resolution
            and all(seeds[key] == self.cfg.dataset[key] for key in ("split_seed", "louvain_seed")),
            "Partition settings differ from frozen inputs",
        )

    def cache(self, stage, split):
        require(stage in LEVELS and split in self.splits, "Unknown stage or split")
        return self.data / "processed" / f"{stage}_{split}.pt"

    def stage_config(self, stage, *, gpu=False):
        require(stage in LEVELS, "Unknown model stage")
        model = OmegaConf.load(ROOT / "configs" / "model" / f"{stage}.yaml")
        if stage == "h1":
            model.fusion = self.cfg.fusion
        cfg = OmegaConf.create(
            dict(
                model=model,
                train=self.cfg.train,
                dataset=self.cfg.dataset,
                general=self.cfg.general,
            )
        )
        cfg.dataset.h = LEVELS[stage]
        cfg.general.update(
            dict(
                name=f"{self.name}_{stage}",
                gpus=int(gpu),
                wandb="disabled",
                test_only=None,
                resume=None,
            )
        )
        return cfg

    def check_files(self, *groups):
        """Check only assets used by the operation, or all assets when groups is empty."""
        count = 0
        for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, relative = line.split("  ", 1)
            path = Path(relative)
            if (
                len(path.parts) < 3
                or path.parts[1] != self.name
                or (groups and path.parts[0] not in groups)
            ):
                continue
            require(
                path.parts[0] in {"data", "saved_models", "results"} and ".." not in path.parts,
                f"Unexpected checksum target {relative}",
            )
            require(sha256(ROOT / path) == digest, f"Checksum mismatch: {relative}")
            count += 1
        require(count > 0, "No matching checksum entries")
        return count
