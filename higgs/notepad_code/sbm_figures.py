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


def qq_panels(output, author, communities, values, *, dataset="SBM", keep=False):
    """Run the original paired Q-Q plotter and check its coordinates before relabelling."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    two = COMPARATOR in communities
    labels = [MODEL, COMPARATOR] if two else [MODEL]
    with warnings.catch_warnings():
        # The pinned notebook uses NumPy's original spelling of method='nearest'.
        warnings.filterwarnings("ignore", message="the .*interpolation.*", category=DeprecationWarning)
        if two:
            # The original wrapper hard-codes the original methods in file headers
            # and the legend. Never publish those temporary outputs as new results.
            with TemporaryDirectory() as tmp:
                author.qq_plots_comms(
                    communities[REFERENCE], communities[MODEL], communities[COMPARATOR],
                    name=str(Path(tmp) / "upstream"),
                )
                figure = plt.gcf()
                axes = figure.get_axes()
        else:
            # The upstream two-series wrapper requires a second model. For the
            # public two-group example use its underlying one-series function.
            figure, axes = plt.subplots(ncols=3, figsize=(12, 4))
            for key, axis in zip(METRICS, axes):
                author.qqplot(values[REFERENCE][key], values[MODEL][key], quantiles=100,
                              ax=axis, label=MODEL, color="tab:blue")

    check(len(axes) == 3, "Expected three community Q-Q axes")
    records = []
    figure.set_size_inches(12.1, 4.25)
    for ax, metric in zip(axes, METRICS):
        # Keep all zeroes, including singleton-community degrees that the
        # log degree axis of the Facebook notebook cannot display.
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        curves, markers = list(ax.lines), list(ax.collections)
        check(len(curves) == len(markers) == len(labels), "Unexpected upstream plot format")
        expected = {m: np.quantile(v[metric], PROB, method="nearest") for m, v in values.items()}
        for method, line, points, color, style in zip(
            labels, curves, markers, ["#00599A", "#B74618"], ["-", "--"]
        ):
            xy = np.column_stack((expected[REFERENCE], expected[method]))
            check(np.array_equal(line.get_xydata(), xy), f"Q-Q line mismatch: {metric}, {method}")
            check(np.array_equal(points.get_offsets(), xy), f"Q-Q points mismatch: {metric}, {method}")
            line.set(label=method, color=color, linewidth=1.7, alpha=1, linestyle=style)
            points.set_color(color)
            points.set_linewidth(.85)
        for i, p in enumerate(PROB):
            row = {"measure": metric, "probability": float(p)}
            row.update({m: a[i] for m, a in expected.items()})
            records.append(row)

        # A common numerical scale within each panel makes the equality line meaningful.
        top = max(float(max(v)) for v in expected.values())
        top = max(1.0, top)
        ax.plot([0, top], [0, top], ls=":", color="#555555", lw=1.3, zorder=0)
        limits = (-.035 * top, 1.04 * top)
        ax.set(xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(metric, fontsize=15, weight="semibold")
        ax.set_xlabel("Test quantile", fontsize=13)
        ax.set_ylabel("Generated quantile" if ax is axes[0] else "", fontsize=13)
        ax.tick_params(labelsize=12, direction="out", length=3)
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_locator(MaxNLocator(nbins=5, integer=metric != "Clustering"))
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].legend(loc="upper left", frameon=False, fontsize=11.5, handlelength=2.0)
    figure.subplots_adjust(left=.071, right=.988, top=.885, bottom=.172, wspace=.24)
    with plt.rc_context({"pdf.fonttype": 42}):
        figure.savefig(output / "community_qq.pdf", bbox_inches="tight", pad_inches=.035,
                       metadata={"Title": f"{dataset} community quantiles", "CreationDate": None})
    write_rows(output / "community_qq.csv", records)
    if keep:
        return figure
    plt.close(figure)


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
