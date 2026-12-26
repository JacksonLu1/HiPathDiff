"""Verify the immutable data, results and models bundled with each preset."""

import csv
from pathlib import Path

from higgs.project import LEVELS, ROOT, require, sha256


def verify_selection(project):
    """Check the two H1 choices against the complete validation history."""
    history = []
    last_step = -1
    with (project.results / "training.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["val/h1_total"]:
                history.append((float(row["val/h1_total"]), int(row["epoch"])))
            last_step = max(last_step, int(row["step"]))
    epochs = project.cfg.train.n_epochs
    cadence = project.cfg.general.check_val_every_n_epochs
    require(
        [n for _, n in history] == list(range(cadence - 1, epochs, cadence)),
        "Incomplete validation history",
    )
    checkpoints = project.manifest["checkpoints"]
    for (_, epoch), name in zip(sorted(history), ("h1.pt", "h1_runner_up.pt")):
        require(epoch == checkpoints[name]["epoch"], f"Unexpected validation selection for {name}")
    last = checkpoints["h1_last.pt"]
    require(
        last["epoch"] == epochs - 1
        and last["global_step"]
        == last_step + 1
        == project.manifest["h1_training"]["h1_optimizer_steps"],
        "Incomplete training history",
    )


def verify(project, files_only=False):
    count = project.check_files()
    verify_selection(project)
    files = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = [
        line.split("  ", 1)[1]
        for line in files
        if Path(line.split("  ", 1)[1]).parts[1] == project.name
    ]
    found = {
        p.relative_to(ROOT).as_posix()
        for folder in (project.data, project.results, project.models)
        for p in folder.rglob("*")
        if p.is_file()
    }
    require(set(expected) == found and len(expected) == len(found), "Asset inventory mismatch")
    raw = project.data / "raw"
    if project.name == "sbm":
        archive = project.hierarchy
        require(
            sha256(project.data / "author_split.json") == archive["split_sha256"],
            "SBM split mismatch",
        )
        for filename, digest in archive["raw_sha256"].items():
            require(sha256(raw / filename) == digest, f"Raw file differs: {filename}")
        for filename, digest in archive["processed_sha256"].items():
            _, split, key, *_ = filename.split("_")
            stage = "glue" if key == "X" else key
            require(sha256(project.cache(stage, split)) == digest, f"Cache differs: {filename}")
    else:
        archive = project.hierarchy
        require(
            sha256(raw / archive["source_name"]) == archive["source_sha256"], "Source hash mismatch"
        )
        require(
            len(archive["partitions"]) == sum(map(len, project.splits.values())),
            "Partition count mismatch",
        )
    total = len(project.splits["test"])
    samples = project.results / "samples"
    require(
        {p.name for p in samples.glob("*.pkl")} == {f"sampled_graph_{i}.pkl" for i in range(total)},
        "Expected all sampled graphs in their original order",
    )
    for file, rows in (("table1.csv", 5), ("table3.csv", 8), ("per_graph.csv", 2 * total)):
        with (project.results / file).open(encoding="utf-8-sig", newline="") as f:
            require(sum(1 for _ in csv.DictReader(f)) == rows, f"Incomplete table {file}")
    print(
        f"{project.name}: {count} checksums OK, {total} generated graphs, "
        f"graph counts {tuple(len(project.splits[s]) for s in ('train','val','test'))}"
    )
    if files_only:
        return
    import torch

    from higgs.models import load_cache, read_weights, restore_model, state_hash

    torch.set_num_threads(1)

    def check_weight(file, stage):
        path = project.models / file
        obj = read_weights(project, stage, path)
        model = restore_model(project, stage, weights=obj)
        require(
            state_hash(model.state_dict()) == state_hash(obj["state_dict"]),
            f"Model changed on load: {file}",
        )
        require(
            all(torch.isfinite(t).all().item() for t in model.state_dict().values()),
            f"Nonfinite tensors in {file}",
        )
        require(
            obj["optimizer_states"] and obj["optimizer_states"][0]["state"],
            f"Optimizer state missing in {file}",
        )

    for stage in LEVELS:
        sizes = [len(load_cache(project, stage, k)) for k in ("train", "val")]
        if project.name == "sbm":
            load_cache(project, stage, "test")
        batch_size = project.cfg.train.batch_size
        steps_per_epoch = (sizes[0] + batch_size - 1) // batch_size
        if stage == "h1":
            budget = project.manifest["h1_training"]
            require(
                batch_size == budget["batch_size"]
                and project.cfg.train.n_epochs == budget["h1_epochs"]
                and steps_per_epoch * project.cfg.train.n_epochs == budget["h1_optimizer_steps"],
                "H1 training budget differs",
            )
        files = ["h1.pt", "h1_runner_up.pt", "h1_last.pt"] if stage == "h1" else [stage + ".pt"]
        for f in files:
            record = project.manifest["checkpoints"][f]
            require(
                (record["epoch"] + 1) * steps_per_epoch == record["global_step"],
                f"Cached training set size and checkpoint steps disagree for {f}",
            )
            check_weight(f, stage)
        print(
            f"  {stage}: {sizes[0]} train / {sizes[1]} validation, {len(files)} strict reloads OK"
        )
