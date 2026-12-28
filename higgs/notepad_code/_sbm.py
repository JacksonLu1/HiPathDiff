"""Inputs, partitions and independent checks for graph visualisations."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE, MODEL, COMPARATOR = "Original", "HiPathDiff", "HiGen"
BASELINES = {
    "HiGen": "571ebea92ac0f2e9d136b45db5b109714bc9935ecd474fe32fb6194e0e00bc50",
    "MGCL": "bdf77fb7e8fc14e08938d936d0184f3ae400cd63d6907aeeea24ee9905eceabb",
    "MomentNet": "e50a2a39061cdf7755ac279eef8946c1d02e48c5276900efdaf4c53b06cc6e0d",
    "GTRANS-GW": "b95c2ffceda6b201c72197660cf513aa02db7ce4a22ca51a412dc795978a960f",
}
GALLERY_HASHES = {
    "planar": "9bd82428b3f088990a3a1d395ab1d7ae8d4f9d0e272c6d0f5e2aa1839da8c957",
    "sbm": BASELINES[COMPARATOR],
    "imdb_binary": "d42711047b27ac08019395e364d0c3eaaf2a0a370021f2097ee72f3ad0e773e1",
}
COUNT, RESOLUTION, SEED = 40, 2, 0
POLICIES = {
    "planar": (40, 1, "largest_connected_component"),
    "sbm": (COUNT, RESOLUTION, "full"),
    "imdb_binary": (200, 1, "largest_connected_component"),
}
METRICS = {"Degree": nx.degree, "Clustering": nx.clustering, "Eccentricity": nx.eccentricity}
PROB = np.linspace(0, 1, 100)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    check(digest(path) == expected, f"Archive checksum mismatch: {path.name}")
    return path


def topology(g):
    check(not g.is_directed() and not g.is_multigraph() and len(g), "Expected a simple graph")
    check(not nx.number_of_selfloops(g), "Unexpected self loop")
    index = {n: i for i, n in enumerate(g)}
    edges = sorted(tuple(sorted((index[u], index[v]))) for u, v in g.edges)
    raw = json.dumps([len(g), edges], separators=(",", ":"))
    return sha256(raw.encode("ascii")).hexdigest()


def external(folder, expected, count=COUNT):
    path = checked(folder / "generated.npz", expected)
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == {f"g{i}" for i in range(count)}, "Incomplete baseline batch")
        result = []
        for i in range(count):
            a = archive[f"g{i}"]
            check(a.ndim == 2 and a.size and np.array_equal(a, a.T), "Invalid adjacency")
            check(not a.diagonal().any() and np.isin(a, [0, 1]).all(), "Expected binary simple graph")
            result.append((i, nx.from_numpy_array(a)))
    return result


def inputs(extra=None, dataset="sbm", *, gallery=False):
    """Use frozen inputs and the same component policy as the project evaluator."""
    from higgs.evaluate import references
    from higgs.metrics import normalize
    from higgs.project import Project

    project = Project(dataset)
    project.check_files("data", "results")
    cfg = project.cfg.evaluation
    n, resolution, policy = POLICIES[dataset]
    ids = project.splits["test"]
    check(len(ids) == n and project.cfg.dataset.split_seed == 1234, "Unexpected split")
    check((cfg.component_policy, cfg.louvain_resolution, cfg.louvain_seed) == (policy, resolution, SEED),
          "Changed evaluation policy")
    real = references(project, ids)
    groups = {REFERENCE: list(zip(ids, real)), MODEL: []}
    samples = project.results / "samples"
    checksums = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest_hex, path = line.split(maxsplit=1)
        if (ROOT / path).parent == samples:
            checksums[Path(path).name] = digest_hex
    check({f"sampled_graph_{i}.pkl" for i in range(n)} == set(checksums), "Unexpected sample IDs")
    for i in range(n):
        filename = f"sampled_graph_{i}.pkl"
        with checked(samples / filename, checksums[filename]).open("rb") as handle:
            graph = pickle.load(handle)
        groups[MODEL].append((i, normalize(graph, policy)))
    if extra is not None:
        check(gallery or dataset == "sbm", "The whole-graph comparison is limited to SBM")
        methods = {COMPARATOR: GALLERY_HASHES[dataset]} if gallery else BASELINES
        for key, value in methods.items():
            folder = extra / ("GTRANS" if key == "GTRANS-GW" else key)
            groups[key] = [(i, normalize(g, policy)) for i, g in external(folder, value, n)]
    return groups


def partition(graph, resolution=RESOLUTION):
    """Partition each graph separately, after the evaluation component policy."""
    g = nx.Graph(graph)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if g.number_of_edges():
        blocks = nx.community.louvain_communities(g, resolution=resolution, weight=None, seed=SEED)
    else:
        blocks = [{v} for v in g]
    check(nx.community.is_partition(g, blocks), "Invalid Louvain partition")
    return [g.subgraph(block) for block in blocks]


def connected_parts(communities):
    """Keep every node, using distances within its component of the induced block.

    Degree and clustering are invariant to this decomposition. Membership,
    block counts and the five illustrative blocks retain the original partition.
    """
    result = {}
    for method, blocks in communities.items():
        parts = []
        for block in blocks:
            components = list(nx.connected_components(block))
            if len(components) == 1:
                parts.append(block)
            else:
                parts.extend(block.subgraph(c) for c in components)
        check(sum(map(len, parts)) == sum(map(len, blocks)), "Lost vertices")
        check(sum(c.size() for c in parts) == sum(c.size() for c in blocks), "Lost edges")
        result[method] = parts
    return result


def community_samples(groups, dataset="sbm"):
    """Illustrations use the first five groups. Every node contributes to quantiles."""
    count, resolution, _ = POLICIES[dataset]
    path = ROOT / "results" / dataset / "per_graph.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        recorded = {}
        for row in csv.DictReader(stream):
            group = row.get("group", row.get("Group")).lower()
            idx = int(row.get("graph_id", row.get("GraphID")))
            recorded[group, idx] = row
    check(len(recorded) == 2 * count, "Incomplete per-graph data")
    selected = [REFERENCE, MODEL] + ([COMPARATOR] if COMPARATOR in groups else [])
    communities, graphs, membership = {}, [], []
    for name, pairs in groups.items():
        check(len(pairs) == len({idx for idx, _ in pairs}) == count, f"Incomplete sample: {name}")
        parts = []
        for idx, g in pairs:
            record = dict(method=name, graph_id=idx, nodes=len(g), edges=g.size(),
                          isolates=nx.number_of_isolates(g), topology_sha256=topology(g))
            graphs.append(record)
            if name not in selected:
                continue
            block = partition(g, resolution)
            if name in (REFERENCE, MODEL):
                source = "real" if name == REFERENCE else "generated"
                old = recorded[source, idx]
                for key, value in [("Nodes", len(g)), ("Edges", g.size()), ("NC", len(block)),
                                   ("MedianCommunitySize", np.median([len(c) for c in block]))]:
                    check(float(old[key]) == value, f"Mismatch in {source}/{idx}/{key}")
            for position, c in enumerate(block):
                membership.append(dict(method=name, graph_id=idx, community=position,
                                       pictured=int(len(parts) < 5), nodes=len(c), edges=c.size(),
                                       node_ids=" ".join(map(str, sorted(c.nodes())))))
                parts.append(c)
        if name in selected:
            check(len(parts) >= 5, "At least five communities are required")
            communities[name] = parts
    return communities, graphs, membership


def node_values(parts):
    """Vectorised independently of the notebook's per-node exception handling."""
    degree, clustering, eccentricity = [], [], []
    for graph in parts:
        degree.extend(value for _, value in graph.degree)
        clustering.extend(nx.clustering(graph).values())
        eccentricity.extend(nx.eccentricity(graph).values())
    return {k: np.asarray(v) for k, v in zip(METRICS, (degree, clustering, eccentricity))}


def calculate(communities, author):
    values, summary = {}, {}
    for method, parts in communities.items():
        values[method] = node_values(parts)
        counts = sum(map(len, parts))
        stats = {}
        for key, fn in METRICS.items():
            a = values[method][key]
            actual = author.all_metric(parts, fn, largest_cc=False)
            check(len(actual) == counts and np.array_equal(np.sort(actual), np.sort(a)),
                  f"Upstream dropped or changed values for {key}/{method}")
            q = np.quantile(a, [0, .25, .5, .75, 1], method="nearest")
            stats[key] = dict(zip(("min", "q25", "median", "q75", "max"), q.tolist()))
            stats[key].update(mean=float(a.mean()), zero_count=int((a == 0).sum()))
        summary[method] = dict(communities=len(parts), nodes=counts, statistics=stats)
    return values, summary
