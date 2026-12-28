"""Reproduce the SBM whole-graph and within-community figures without resampling.

Run from the repository root:
    python -m higgs.notepad_code.sbm_figures --output runs/sbm_figures
See docs/sbm_figures.md for the four optional comparison inputs and offline use.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import warnings

import networkx as nx
import numpy as np

from higgs.project import new_run
from . import _higgs
from ._sbm import (
    COMPARATOR, METRICS, MODEL, PROB, REFERENCE, RESOLUTION, SEED,
    calculate, check, community_samples, digest, inputs,
)


def write_rows(path, records):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def save_png(folder, label, graphs, function):
    import matplotlib.pyplot as plt
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"{label}.png"
    function(graphs, largest_cc=False, label=str(filename.with_suffix("")))
    plt.close("all")
    with Image.open(filename) as image:
        check(image.size == (3600, 3600), "Unexpected upstream rendering size")
        check(image.convert("L").getextrema()[0] < 220, f"Empty drawing: {label}")
        image.load()


def check_axes(axes, labels):
    """Check the notebook frame and axis conventions, then identify the real methods."""
    check(len(axes) == 3, "Expected three community Q-Q axes")
    for ax, metric in zip(axes, METRICS):
        scale = "log" if metric == "Degree" else "linear"
        check((ax.get_xscale(), ax.get_yscale()) == (scale, scale), f"Unexpected scale: {metric}")
        check(ax.get_xlabel() == "Original Quantiles" and ax.get_ylabel() == "Sampled Quantiles",
              f"Unexpected labels: {metric}")
        check(ax.get_title() == metric, f"Unexpected panel: {metric}")
        check(all(ax.spines[k].get_visible() for k in ("top", "right", "bottom", "left")),
              f"Incomplete frame: {metric}")
        check(len(ax.lines) == len(ax.collections) == len(labels), "Changed Q-Q series")
        for method, line, color in zip(labels, ax.lines, ("orange", "green")):
            check(line.get_color() == color, f"Changed upstream color: {metric}")
            line.set_label(method)
    legend = axes[1].get_legend()
    check(legend is not None and len(legend.get_texts()) == len(labels), "Missing upstream legend")
    for text, method in zip(legend.get_texts(), labels):
        text.set_text(method)


def qq_panels(output, author, communities, values, *, dataset="SBM", keep=False):
    """Keep the upstream plot. Replace only the hard-coded method names and CSV headers."""
    import matplotlib.pyplot as plt

    two = COMPARATOR in communities
    labels = [MODEL, COMPARATOR] if two else [MODEL]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the .*interpolation.*", category=DeprecationWarning)
        if two:
            # Unmodified cell 10 also saves a PNG and CSV headed HiGGs/BTER.
            # Keep those temporary files separate from this project's results.
            with TemporaryDirectory() as tmp:
                author.qq_plots_comms(
                    communities[REFERENCE], communities[MODEL], communities[COMPARATOR],
                    name=str(Path(tmp) / "upstream"),
                )
                figure = plt.gcf()
                axes = figure.get_axes()
        else:
            # With no comparison archive, the three-group wrapper cannot run.
            # Use its single-series helper with the same labels, colors and scales.
            figure, axes = plt.subplots(ncols=3, figsize=(12, 4))
            for key, axis in zip(METRICS, axes):
                author.qqplot(values[REFERENCE][key], values[MODEL][key], quantiles=100,
                              ax=axis, label=MODEL, color="orange")
                axis.set(xlabel="Original Quantiles", ylabel="Sampled Quantiles", title=key)
            axes[0].set_xscale("log")
            axes[0].set_yscale("log")
            axes[1].legend(shadow=True)
            figure.tight_layout()

    check_axes(axes, labels)
    records = []
    for ax, metric in zip(axes, METRICS):
        expected = {m: np.quantile(v[metric], PROB, method="nearest") for m, v in values.items()}
        for method, line, points in zip(labels, ax.lines, ax.collections):
            xy = np.column_stack((expected[REFERENCE], expected[method]))
            check(np.array_equal(line.get_xydata(), xy), f"Q-Q line mismatch: {metric}, {method}")
            check(np.array_equal(points.get_offsets(), xy), f"Q-Q points mismatch: {metric}, {method}")
        for i, p in enumerate(PROB):
            row = {"measure": metric, "probability": float(p)}
            row.update({m: a[i] for m, a in expected.items()})
            records.append(row)

    # Zero degree is included in the data and CSV, but is outside the log axes.
    with plt.rc_context({"pdf.fonttype": 42}):
        figure.savefig(output / "community_qq.pdf",
                       metadata={"Title": f"{dataset} community quantiles", "CreationDate": None})
    write_rows(output / "community_qq.csv", records)
    if keep:
        return figure
    plt.close(figure)


def target_counts(parts):
    """Audit the input node attributes without assigning or inferring labels."""
    from collections import Counter

    def counts(graphs):
        return dict(Counter(str(data.get("target", "missing")) for g in graphs for _, data in g.nodes(data=True)))

    return {"all_nodes": counts(parts), "first_five": counts(parts[:5]), "sizes": [len(g) for g in parts[:5]]}


def run(output, notebooks=None, baselines=None):
    import matplotlib
    matplotlib.use("Agg")
    import pygraphviz

    start = datetime.now(timezone.utc).isoformat()
    graphviz = subprocess.run(["sfdp", "-V"], check=True, capture_output=True, text=True)
    check(not output.exists(), "Choose a new output directory to preserve existing results")
    functions = _higgs.load_functions(notebooks)
    groups = inputs(baselines)
    communities, graphs, members = community_samples(groups)
    check(all(nx.is_connected(c) for parts in communities.values() for c in parts),
          "SBM expects connected communities for the paper's eccentricity definition")
    values, stats = calculate(communities, functions)
    output = new_run("sbm", "figures", output)
    write_rows(output / "graphs.csv", graphs)
    write_rows(output / "communities.csv", members)
    qq_panels(output, functions, communities, values)
    for name, pairs in groups.items():
        print(f"Whole graphs: {name}, n={len(pairs)}", flush=True)
        save_png(output / "whole", name, [g for _, g in pairs], functions.vis_big_graph)
    for name, parts in communities.items():
        print(f"Communities: {name}, n={len(parts)}, first five shown", flush=True)
        save_png(output / "communities", name, parts[:5], functions.vis_communities)

    record = {
        "started_utc": start, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "SBM", "split_seed": 1234, "whole_graphs_per_group": 40,
        "order": "Frozen test IDs and increasing generated sample IDs",
        "louvain": {"weight": None, "resolution": RESOLUTION, "seed": SEED, "per_graph": True},
        "metric": "Node-level within-community nearest quantiles, 100 probabilities in [0, 1]",
        "illustrations": "First five Louvain blocks in order, no size or appearance filtering",
        "interpretation": "Eccentricity is max distance inside the induced block, not the whole-graph path MMD.",
        "upstream": {"commit": _higgs.REVISION, "notebook_sha256": _higgs.NOTEBOOKS,
                     "function_sha256": {k: v[2] for k, v in _higgs.FUNCTIONS.items()}},
        "networkx": nx.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "pygraphviz": pygraphviz.__version__, "graphviz": (graphviz.stdout + graphviz.stderr).strip(),
        "community_statistics": stats,
        "node_targets": {k: target_counts(v) for k, v in communities.items()},
        "qq_source": "qq_plots_comms" if COMPARATOR in groups else "qqplot (one series)",
        "qq_axes": "Original Quantiles vs Sampled Quantiles, full frames, log-log degree. "
                   "Zeroes retained in the CSV, invisible on log axes.",
        "sha256": {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    (output / "manifest.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Completed {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
    parser.add_argument("--notebooks", type=Path, help="Read both pinned HiGGs notebooks locally")
    parser.add_argument("--baselines", type=Path, help="Parent of the four archived baseline directories")
    args = parser.parse_args()
    run(args.output, args.notebooks, args.baselines)


if __name__ == "__main__":
    main()
