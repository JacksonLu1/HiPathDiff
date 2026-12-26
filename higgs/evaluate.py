"""Evaluate sampled graphs against the original held-out graph IDs."""

import csv
import pickle
from pathlib import Path

import networkx as nx
import torch

from higgs.metrics import graph_stats, normalize, table1, table3
from higgs.project import new_run, read_json, require, sha256, write_json


def record_graph(record):
    graph = nx.Graph()
    graph.add_nodes_from(range(record["n"]))
    graph.add_edges_from(record["edges"])
    nx.set_node_attributes(graph, 0, "target")
    return graph


def references(project, ids):
    """For collection datasets check topology against the raw graphs before LCC selection."""
    root = project.data / "raw"
    if project.name == "sbm":
        raw = torch.load(root / "sbm_200.pt", map_location="cpu", weights_only=False)[0]
        return [nx.from_numpy_array(raw[i].numpy()) for i in ids]
    records = {r["id"]: r for r in project.hierarchy["graphs"]}
    if project.name == "imdb_binary":
        original = {
            r["id"]: record_graph(r) for r in read_json(root / "imdb_binary.json")["graphs"]
        }
    else:
        raw = torch.load(root / "planar_64_200.pt", map_location="cpu", weights_only=False)[0]
        original = {i: nx.from_numpy_array(raw[i].numpy()) for i in ids}
    result = []
    for i in ids:
        graph = record_graph(records[i])
        require(
            set(original[i]) == set(graph) and original[i].edges == graph.edges,
            f"Original topology mismatch for test graph {i}",
        )
        result.append(normalize(graph, project.cfg.evaluation.component_policy))
    return result


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_errors(project, metrics, summary, rows):
    """Compare raw numerical cells in both bundled table schemas."""

    def recorded(name):
        with (project.results / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    result = {}
    for name, actual in [("table1", metrics), ("table3", summary), ("per_graph", rows)]:
        reference = recorded(name)
        require(len(reference) == len(actual), f"Incomplete {name}")
        errors = []
        for old, new in zip(reference, actual):
            for key, value in old.items():
                canonical = {
                    "metric": "Metric",
                    "value": "Value",
                    "kernel": "Kernel",
                    "real": "RealMean",
                    "generated": "GeneratedMean",
                    "group": "Group",
                    "graph_id": "GraphID",
                }.get(key, key)
                observed = new[canonical]
                if isinstance(observed, str):
                    require(value.lower() == observed.lower(), f"Row mismatch for {name} {key}")
                else:
                    errors.append(abs(float(value) - observed))
                    if name == "table1":
                        result["table1_" + new["Metric"]] = errors[-1]
        result[name] = max(errors)
    return result


def evaluate(project, samples=None, output=None, check=False, preview=False):
    project.check_files("data", "results")
    samples = Path(samples).resolve() if samples else project.results / "samples"
    files = list(samples.glob("sampled_graph_*.pkl"))
    n = len(files)
    paths = [samples / f"sampled_graph_{i}.pkl" for i in range(n)]
    require(
        n and set(files) == set(paths),
        "Expected consecutively numbered sampled_graph_<i>.pkl files",
    )
    test = project.splits["test"]
    require(
        n == len(test) or (preview and n < len(test) and not check),
        f"Expected {len(test)} graphs, got {n}. Use --preview for a diagnostic subset.",
    )
    recipe = samples.parent / "recipe.json"
    if recipe.is_file():
        metadata = read_json(recipe)
        require(
            metadata["dataset"] == project.name
            and metadata["hierarchy_sha256"] == project.cfg.hierarchy_sha256,
            "Samples belong to a different dataset or split",
        )
    inputs = {p.name: sha256(p) for p in paths}
    if (samples.parent / "samples.json").is_file():
        require(inputs == read_json(samples.parent / "samples.json"), "Sample files changed")
    real = references(project, test[:n])
    cfg = project.cfg.evaluation
    generated = []
    for path in paths:
        with path.open("rb") as f:
            generated.append(normalize(pickle.load(f), cfg.component_policy))
    out = new_run(project.name, "evaluate", output)
    print(f"Evaluating {n} graphs in {out}", flush=True)
    metrics = table1(real, generated)
    rows = [
        graph_stats(graph, group, index, cfg.louvain_resolution, cfg.louvain_seed)
        for group, ids, graphs in (("Real", test[:n], real), ("Generated", range(n), generated))
        for index, graph in zip(ids, graphs)
    ]
    summary = table3(rows)
    for name, records in (("table1", metrics), ("table3", summary), ("per_graph", rows)):
        save_csv(out / (name + ".csv"), records)
    report = {
        "dataset": project.name,
        "component_policy": cfg.component_policy,
        "evaluation_resolution": cfg.louvain_resolution,
        "louvain_seed": cfg.louvain_seed,
        "test_graph_ids": test[:n],
        "partial": n < len(test),
        "hierarchy_sha256": project.cfg.hierarchy_sha256,
        "sample_sha256": inputs,
    }
    if check:
        report["max_abs_error"] = reference_errors(project, metrics, summary, rows)
    write_json(out / "evaluation.json", report)
    if check:
        print("Largest absolute errors", report["max_abs_error"])
        require(
            max(report["max_abs_error"].values()) < 1e-8, "Results differ from the bundled tables"
        )
    return report
