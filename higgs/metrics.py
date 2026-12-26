"""Mixed Gaussian kernels used by the HiGGs collection evaluator.

Follows the HiGGs / DiGress / GRAN histogram convention. In particular,
the metric named Eccentricity uses all shortest paths, including the diagonal.
"""

from functools import lru_cache

import networkx as nx
import numpy as np
from pyemd import emd
from scipy.linalg import eigvalsh, toeplitz

from higgs.project import require

KERNELS = {
    "Nodes": "Gaussian-TV",
    "Degree": "Gaussian-EMD",
    "Clustering": "Gaussian-EMD",
    "Eccentricity": "Gaussian",
    "Spectre": "Gaussian-EMD",
}
FIELDS = (
    "Nodes",
    "Edges",
    "Diameter",
    "NC",
    "MedianCommunitySize",
    "Clustering",
    "Density",
    "Transitivity",
)


def largest(graph):
    return graph.subgraph(max(nx.connected_components(graph), key=len))


def normalize(graph, policy):
    require(isinstance(graph, nx.Graph) and len(graph) > 0, "Expected a non-empty NetworkX graph")
    graph = nx.Graph(graph)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    if policy == "largest_connected_component":
        return largest(graph).copy()
    require(policy == "full", "Unknown component selection policy")
    return graph


def spectrum(graph):
    # Report eigensolver errors rather than silently substituting a zero spectrum.
    eigenvalues = eigvalsh(nx.normalized_laplacian_matrix(graph).toarray())
    hist = np.histogram(eigenvalues, bins=200, range=(-1e-5, 2))[0]
    require(hist.sum() > 0, "Empty Laplacian spectrum")
    return hist / hist.sum()


def descriptors(graphs):
    result = {metric: [] for metric in KERNELS}
    result["Nodes"] = [np.bincount([len(g) for g in graphs])]
    for g in graphs:
        result["Degree"].append(np.asarray(nx.degree_histogram(g)))
        cc = np.asarray(list(nx.clustering(g).values()))
        result["Clustering"].append(np.histogram(cc, bins=100, range=(0, 1))[0])
        paths = [
            d for _, distances in nx.shortest_path_length(largest(g)) for d in distances.values()
        ]
        result["Eccentricity"].append(np.histogram(paths, bins=50)[0])
        result["Spectre"].append(spectrum(g))
    return result


@lru_cache(maxsize=128)
def ground_distance(n, scale):
    return toeplitz(range(n)).astype(float) / scale


def distance(a, b, kernel, scale):
    n = max(len(a), len(b))
    if len(a) != n:
        a = np.pad(a, (0, n - len(a)))
    if len(b) != n:
        b = np.pad(b, (0, n - len(b)))
    if kernel == "Gaussian-EMD":
        return emd(a, b, ground_distance(n, scale))
    if kernel == "Gaussian-TV":
        return np.abs(a - b).sum() / 2.0
    if kernel == "Gaussian":
        return np.linalg.norm(a - b, 2)
    raise ValueError(kernel)


def mmd(real, generated, metric):
    """Biased MMD squared including the diagonal. Retain the original summation order."""
    eps = 0.0 if metric == "Eccentricity" else 1e-6
    sigma, scale = (0.1, 100) if metric == "Clustering" else (1.0, 1.0)
    kernel = KERNELS[metric]
    values = []
    indices = {}

    def encode(histograms):
        keys = []
        for hist in histograms:
            h = np.ascontiguousarray(hist / (hist.sum() + eps), dtype=np.float64)
            require(h.ndim == 1 and np.all(np.isfinite(h)) and h.sum() > 0, "Invalid histogram")
            key = h.tobytes()
            if key not in indices:
                indices[key] = len(values)
                values.append(h)
            keys.append(indices[key])
        return keys

    left, right = encode(real), encode(generated)

    @lru_cache(maxsize=None)
    def kernel_value(i, j):
        d = distance(values[i], values[j], kernel, scale)
        return np.exp(-d * d / (2 * sigma * sigma))

    def discrepancy(x, y):
        return sum(sum(kernel_value(i, j) for j in y) for i in x) / (len(x) * len(y))

    value = float(
        discrepancy(left, left) + discrepancy(right, right) - 2 * discrepancy(left, right)
    )
    kernel_value.cache_clear()
    require(np.isfinite(value) and -1e-8 <= value <= 2 + 1e-8, f"Invalid {metric} MMD")
    return value


def table1(real, generated):
    require(
        len(real) == len(generated) > 0, "The two graph collections must have the same nonzero size"
    )
    x, y = descriptors(real), descriptors(generated)
    rows = []
    for metric, kernel in KERNELS.items():
        value = mmd(x[metric], y[metric], metric)
        print(f"{metric:15s} {kernel:13s} {value:.10f}", flush=True)
        rows.append({"Metric": metric, "Kernel": kernel, "Value": value})
    return rows


def graph_stats(graph, group, index, resolution, seed):
    if graph.number_of_edges():
        communities = nx.community.louvain_communities(
            graph, resolution=resolution, seed=seed, weight=None
        )
    else:
        communities = [{node} for node in graph]
    return dict(
        Group=group,
        GraphID=index,
        Nodes=len(graph),
        Edges=graph.number_of_edges(),
        Diameter=nx.diameter(largest(graph)),
        NC=len(communities),
        MedianCommunitySize=float(np.median([len(c) for c in communities])),
        Clustering=nx.average_clustering(graph),
        Density=nx.density(graph),
        Transitivity=nx.transitivity(graph),
    )


def table3(rows):
    summary = []
    for field in FIELDS:
        row = {"Metric": field}
        for group in ("Real", "Generated"):
            values = np.array([r[field] for r in rows if r["Group"] == group], dtype=float)
            require(values.size and np.isfinite(values).all(), f"Invalid {field} values")
            row[group + "Mean"] = float(values.mean())
            row[group + "Std"] = float(values.std(ddof=0))
        summary.append(row)
    return summary
