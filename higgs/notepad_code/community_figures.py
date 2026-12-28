"""Node-level community Q-Q plots and five illustrative blocks per group.

Run python -m higgs.notepad_code.community_figures --output runs/communities.
The manuscript uses SBM. The other two datasets are separate diagnostic pages.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np

from higgs.project import new_run
from . import _higgs
from ._sbm import (
    COMPARATOR, GALLERY_HASHES, MODEL, POLICIES, REFERENCE, ROOT, SEED,
    calculate, check, community_samples, connected_parts, digest, inputs, topology,
)
from .sbm_figures import qq_panels, write_rows

NAMES = {"planar": "Planar", "sbm": "SBM", "imdb_binary": "IMDB-BINARY"}
TITLES = {REFERENCE: "Test graphs", MODEL: MODEL, COMPARATOR: COMPARATOR}
COLORS = ("#2065A9", "#D88013", "#178773", "#9853A4", "#BE3B49")
VARIANTS = ("original", "colored")


def display_blocks(parts):
    """Assign local display indices on copies only. Do not infer node labels."""
    views = []
    for i, block in enumerate(parts[:5]):
        view = block.copy()
        nx.set_node_attributes(view, i, "target")
        check(topology(view) == topology(block), "Display copy changed the graph")
        views.append(view)
    return views


def draw_blocks(folder, author, parts, method, colored):
    """Use the author's SFDP layout. Retain vector coordinates for the PDF."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.colors import ListedColormap

    folder.mkdir(parents=True, exist_ok=True)
    label = folder / method
    shown = display_blocks(parts) if colored else parts[:5]
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / method if colored else label
        author.vis_communities(shown, largest_cc=False, label=str(target))
        fig = plt.gcf()
        ax, = fig.axes
        edges = [a for a in ax.collections if isinstance(a, LineCollection)]
        nodes = [a for a in ax.collections if isinstance(a, PathCollection)]
        check(len(edges) == 1 and len(nodes) <= 1, "Unexpected upstream graph artists")
        segments = np.asarray(edges[0].get_segments())
        check(len(segments) == sum(g.size() for g in shown), "Incomplete community edges")
        if colored:
            check(len(nodes) == 1, "Missing display nodes")
            points = nodes[0]
            labels = np.repeat(np.arange(5), [len(g) for g in shown])
            check(np.array_equal(points.get_array(), labels), "Display indices changed")
            size = np.clip(5100 / len(labels), 40, 145)
            points.set_cmap(ListedColormap(COLORS))
            points.set_clim(-.5, 4.5)
            points.set_sizes([size])
            points.set_edgecolor("white")
            points.set_linewidth(.85)
            edges[0].set(color="#384C61", alpha=.55, linewidth=1.2)
            fig.savefig(label.with_suffix(".png"), dpi=600)
        fig.canvas.draw()
        # Transfer artists in data coordinates, retaining the original drawing's
        # limits. This avoids recomputing the layout or rasterizing the gallery.
        drawing = dict(xlim=ax.get_xlim(), ylim=ax.get_ylim(), segments=segments,
                       edge_color=edges[0].get_colors().copy(),
                       edge_width=edges[0].get_linewidths().copy())
        if nodes:
            points = nodes[0]
            drawing.update(xy=np.array(points.get_offsets()), size=points.get_sizes().copy(),
                           face=points.get_facecolors().copy(), edge=points.get_edgecolors().copy(),
                           width=points.get_linewidths().copy())
            check(len(drawing["xy"]) == sum(map(len, shown)), "Missing node coordinates")
        plt.close(fig)
        return drawing


def draw_panel(ax, drawing):
    from matplotlib.collections import LineCollection

    ax.set(xlim=drawing["xlim"], ylim=drawing["ylim"])
    ax.add_collection(LineCollection(drawing["segments"], colors=drawing["edge_color"],
                                     linewidths=.62 * drawing["edge_width"]))
    if "xy" in drawing:
        x, y = drawing["xy"].T
        ax.scatter(x, y, s=.36 * drawing["size"], facecolors=drawing["face"],
                   edgecolors=drawing["edge"], linewidths=.60 * drawing["width"], zorder=3)
    ax.axis("off")


def describe(groups, author):
    parts = connected_parts(groups)
    values, stats = calculate(parts, author)
    for name, blocks in groups.items():
        broken = [g for g in blocks if not nx.is_connected(g)]
        stats[name].update(communities=len(blocks), connected_parts=len(parts[name]),
                           disconnected_blocks=len(broken), nodes_in_disconnected_blocks=sum(map(len, broken)),
                           first_five_sizes=[len(g) for g in blocks[:5]])
    return parts, values, stats


def plot_page(fig, pdf, directory, dataset, series, stats, colored):
    """Compose Figure 2-style panels. Quantile artists stay fixed in both versions."""
    from matplotlib.lines import Line2D

    n, resolution, _ = POLICIES[dataset]
    fig.set_size_inches(12.1, 10.35)
    fig.subplots_adjust(left=.067, right=.984, bottom=.568, top=.848, wspace=.25)
    ink, muted = "#162E45", "#435469"
    extra = []
    panels = []

    def label(x, y, s, size=11, weight="normal", color=ink, **kwargs):
        extra.append(fig.text(x, y, s, fontsize=size, weight=weight, color=color, **kwargs))

    label(.053, .944, f"{NAMES[dataset]}   /   Within-community structure", 20, "semibold")
    label(.949, .945, "HiPathDiff", 14, "semibold", "#255F92", ha="right")
    label(.053, .908, f"{n} graphs per group     ·     Louvain resolution {resolution}     ·     "
          "100 nearest quantiles     ·     Dotted line indicates equality", 11.5, color=muted)
    for y in (.889, .468, .078):
        line = Line2D([.053, .949], [y, y], color="#BCC9D5", lw=.8, transform=fig.transFigure)
        fig.add_artist(line)
        extra.append(line)
    label(.5, .487, "(a)   Node quantiles across all communities", 12, "semibold", ha="center")
    step = .90 / len(series)
    for index, (method, item) in enumerate(series.items()):
        center = .05 + step * (index + .5)
        # Use the same square viewport as the author renderer.
        side = .269
        width = side * 10.35 / 12.1
        ax = fig.add_axes([center - width / 2, .177, width, side])
        panels.append(ax)
        draw_panel(ax, item)
        label(center, .144, f"({chr(98 + index)})   {TITLES[method]}", 13, "semibold", ha="center")
        m = stats[method]
        label(center, .116, f"{m['communities']:,} communities   ·   {m['nodes']:,} nodes",
              10.8, color=muted, ha="center")
    note = ("First five communities in each collection. Colors identify communities within a panel only."
            if colored else
            "First five communities in each collection. The original renderer can omit markers without node labels.")
    label(.053, .046, note, 10.5, color=muted)
    affected = [f"{name} ({s['nodes_in_disconnected_blocks']} nodes)"
                for name, s in stats.items() if s["disconnected_blocks"]]
    foot = ("Eccentricity uses connected components for disconnected blocks in " + ", ".join(affected) + "."
            if affected else "Eccentricity is the longest distance from a node within its own induced community.")
    label(.053, .021, foot, 10.5, color=muted)
    pdf.savefig(fig)
    fig.savefig(directory / "comparison.pdf", metadata={"Title": NAMES[dataset], "CreationDate": None})
    fig.savefig(directory / "comparison.png", dpi=220)
    for obj in panels + extra:
        obj.remove()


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
    with plt.rc_context({"pdf.fonttype": 42}), ExitStack() as stack:
        pages = {v: stack.enter_context(PdfPages(output / f"{v}.pdf", metadata={
            "Title": "HiPathDiff | Within-community structure", "CreationDate": None,
        })) for v in VARIANTS}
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
            fig = qq_panels(folder, author, parts, values, dataset=title, keep=True)
            for variant, pdf in pages.items():
                colored = variant == "colored"
                directory = folder / variant
                series = {name: draw_blocks(directory, author, groups, name, colored)
                          for name, groups in blocks.items()}
                plot_page(fig, pdf, directory, dataset, series, stats, colored)
            plt.close(fig)
            count, resolution, policy = POLICIES[dataset]
            report[dataset] = {
                "component_policy": policy, "graphs_per_group": count, "resolution": resolution,
                "split_sha256": digest(ROOT / "data" / dataset / "splits.json"),
                "comparison_sha256": GALLERY_HASHES[dataset] if extra is not None else None,
                "statistics": stats,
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
        "color": "The colored variant uses within-panel indices on copies. No inter-panel matching.",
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
