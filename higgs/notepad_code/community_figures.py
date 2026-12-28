"""Node-level community Q-Q plots and five illustrative blocks per group.

Run python -m higgs.notepad_code.community_figures --output runs/communities.
The manuscript uses SBM. The other two datasets are separate diagnostic pages.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import networkx as nx
import numpy as np

from higgs.project import new_run
from . import _higgs
from ._sbm import (
    GALLERY_HASHES, POLICIES, ROOT, SEED,
    calculate, check, community_samples, connected_parts, digest, inputs,
)
from .sbm_figures import qq_panels, save_png, target_counts, write_rows

NAMES = {"planar": "Planar", "sbm": "SBM", "imdb_binary": "IMDB-BINARY"}


def describe(groups, author):
    parts = connected_parts(groups)
    values, stats = calculate(parts, author)
    for name, blocks in groups.items():
        broken = [g for g in blocks if not nx.is_connected(g)]
        stats[name].update(communities=len(blocks), connected_parts=len(parts[name]),
                           disconnected_blocks=len(broken), nodes_in_disconnected_blocks=sum(map(len, broken)),
                           first_five_sizes=[len(g) for g in blocks[:5]])
    return parts, values, stats


def plot_page(fig, pdf, directory, dataset, stats):
    """Place the upstream Q-Q axes and unmodified community PNGs on one page."""
    from matplotlib.lines import Line2D
    from PIL import Image

    n, resolution, _ = POLICIES[dataset]
    # Translate the complete subplot row without changing its physical size.
    width, height = fig.get_size_inches()
    positions = [axis.get_position().bounds for axis in fig.axes]
    fig.set_size_inches(width, 10.35)
    for axis, (x, y, w, h) in zip(fig.axes, positions):
        axis.set_position([x, .496 + y * height / 10.35, w, h * height / 10.35])

    def label(x, y, s, size=11, weight="normal", color="#162E45", **kwargs):
        fig.text(x, y, s, fontsize=size, weight=weight, color=color, **kwargs)

    muted = "#435469"
    label(.053, .944, f"{NAMES[dataset]}   /   Within-community structure", 20, "semibold")
    label(.949, .945, "HiPathDiff", 14, "semibold", "#255F92", ha="right")
    label(.053, .908, f"{n} graphs per group     ·     Louvain resolution {resolution}     ·     "
          "100 nearest quantiles     ·     Degree on log scales", 11.5, color=muted)
    for y in (.889, .461, .078):
        fig.add_artist(Line2D([.053, .949], [y, y], color="#BCC9D5", lw=.8, transform=fig.transFigure))
    label(.5, .474, "(a)   Node quantiles across all communities", 12, "semibold", ha="center")
    step = .90 / len(stats)
    for index, (method, m) in enumerate(stats.items()):
        center = .05 + step * (index + .5)
        side = .270
        size = side * 10.35 / width
        ax = fig.add_axes([center - size / 2, .175, size, side])
        with Image.open(directory / f"{method}.png") as image:
            ax.imshow(image, interpolation="none")
        ax.axis("off")
        label(center, .144, f"({chr(98 + index)})   {method}", 13, "semibold", ha="center")
        label(center, .116, f"{m['communities']:,} communities   ·   {m['nodes']:,} nodes",
              10.8, color=muted, ha="center")
    label(.053, .046, "First five communities per group. The original renderer uses existing node targets only.",
          10.5, color=muted)
    affected = [f"{name} ({s['nodes_in_disconnected_blocks']} nodes)"
                for name, s in stats.items() if s["disconnected_blocks"]]
    foot = ("Eccentricity uses connected components for disconnected blocks in " + ", ".join(affected) + "."
            if affected else "Eccentricity is the maximum distance from a node within its induced community.")
    label(.053, .021, foot, 10.5, color=muted)
    pdf.savefig(fig)
    fig.savefig(directory / "comparison.pdf", metadata={"Title": NAMES[dataset], "CreationDate": None})
    fig.savefig(directory / "comparison.png", dpi=220)


def run(output, notebooks=None, baselines=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import pygraphviz

    started = datetime.now(timezone.utc).isoformat()
    check(not output.exists(), "Choose a new output directory")
    version = subprocess.run(["sfdp", "-V"], capture_output=True, text=True, check=True)
    author = _higgs.load_functions(notebooks)
    output = new_run("collection", "community_figures", output)
    report = {}
    # Font subsetting occurs on PdfPages.close(), so keep the context active
    # through finalisation as well as individual page rendering.
    with plt.rc_context({"pdf.fonttype": 42}), PdfPages(
        output / "original.pdf", metadata={"Title": "HiPathDiff | Within-community structure", "CreationDate": None}
    ) as pdf:
        for dataset, title in NAMES.items():
            print(f"Computing {title} community statistics", flush=True)
            folder = output / dataset
            folder.mkdir()
            extra = (baselines / dataset) if baselines is not None else None
            batches = inputs(extra, dataset, gallery=True)
            blocks, graphs, members = community_samples(batches, dataset)
            parts, values, stats = describe(blocks, author)
            write_rows(folder / "graphs.csv", graphs)
            write_rows(folder / "communities.csv", members)
            directory = folder / "original"
            for name, parts_to_show in blocks.items():
                save_png(directory, name, parts_to_show[:5], author.vis_communities)
            fig = qq_panels(folder, author, parts, values, dataset=title, keep=True)
            plot_page(fig, pdf, directory, dataset, stats)
            plt.close(fig)
            count, resolution, policy = POLICIES[dataset]
            report[dataset] = {
                "component_policy": policy, "graphs_per_group": count, "resolution": resolution,
                "split_sha256": digest(ROOT / "data" / dataset / "splits.json"),
                "comparison_sha256": GALLERY_HASHES[dataset] if extra is not None else None,
                "statistics": stats,
                "node_targets": {k: target_counts(v) for k, v in blocks.items()},
            }
    record = {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "upstream": {"commit": _higgs.REVISION, "notebooks": _higgs.NOTEBOOKS,
                     "functions": {k: v[2] for k, v in _higgs.FUNCTIONS.items()}},
        "graphviz": (version.stdout + version.stderr).strip(), "pygraphviz": pygraphviz.__version__,
        "numpy": np.__version__, "networkx": nx.__version__, "matplotlib": matplotlib.__version__,
        "split_seed": 1234, "louvain_seed": SEED, "weight": None,
        "order": "Frozen test IDs, ascending generated IDs. Illustrations use the first five blocks.",
        "statistics": "Every node, equal weight. 100 nearest quantiles including the endpoints.",
        "eccentricity": "Max finite distance inside the induced community, component-wise if necessary.",
        "color": "Native vis_communities output. No synthetic node targets.",
        "qq_source": "qq_plots_comms" if baselines is not None else "qqplot (one series)",
        "qq_axes": "Closed frames. Degree uses log-log axes. The CSV retains zeroes.",
        "datasets": report,
        "sha256": {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    (output / "manifest.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Completed {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
    parser.add_argument("--notebooks", type=Path, help="Local folder of pinned HiGGs notebooks")
    parser.add_argument("--baselines", type=Path, help="Parent of dataset/HiGen/generated.npz archives")
    args = parser.parse_args()
    run(args.output, args.notebooks, args.baselines)


if __name__ == "__main__":
    main()
