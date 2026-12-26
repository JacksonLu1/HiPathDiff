"""Hierarchical sampling with the original order of model construction and draws."""

import copy
import pickle
from pathlib import Path

import networkx as nx
import torch
from omegaconf import OmegaConf
from torch_geometric.utils import dense_to_sparse

from higgs.interface import (
    audit_glue_training_cache,
    interface_options,
    seed_sampling,
    write_json,
)
from higgs.models import read_weights, restore_model
from higgs.project import LEVELS, new_run, require, sha256
from higgs.project import write_json as write_receipt
from higgs.sampling import (
    build_from_components,
    get_glue_model,
    get_h1_graphs,
    get_h2_graph,
    get_inter_edges,
    prepare_glue_dataset,
)


def sample_graph(cfg, load_stage, output, graph_number):
    """Generate one graph with the H2 → H1 → Glue chain."""
    h1_batch_size = cfg.general.h1_batch_size
    glue_batch_size = cfg.general.glue_batch_size
    # Get the h2 template graph (Stage One)
    interface_cfg = interface_options(cfg)
    h2_graph, h2_full_nx, h2_used_nx, h2_audit = get_h2_graph(
        cfg, load_stage, intermediate_figures=False, graph_number=graph_number, return_audit=True
    )

    # Store the node categories and the edges between them
    h1_graph_types = h2_graph[0][0]
    h2_graph_adj = h2_graph[0][1]

    # Get h1 graphs for each node in h2 (Stage Two)
    # h1_label_mapping gives keys for relabelling later - in order that they were generated
    (
        h1_adjs,
        h1_node_types,
        h1_label_mapping,
        node_to_class,
        n_nodes_counter,
        h1_full_nx,
        h1_used_nx,
        h1_audit,
    ) = get_h1_graphs(cfg, load_stage, h1_graph_types, h1_batch_size, return_audit=True)

    sampled_h2_node_count = int(h1_graph_types.shape[0])
    sampled_h1_count = len(h1_adjs)
    if sampled_h1_count != sampled_h2_node_count:
        raise RuntimeError(
            "H2-to-H1 mapping mismatch: "
            f"sampled_h1_count={sampled_h1_count}, "
            f"sampled_h2_node_count={sampled_h2_node_count}"
        )
    if len(h1_node_types) != sampled_h1_count:
        raise RuntimeError("H1 adjacency/node-type counts do not match")
    if len(h1_label_mapping) != sampled_h1_count:
        raise RuntimeError("H1 community mapping count does not match H2 nodes")
    expected_community_ids = set(range(sampled_h2_node_count))
    actual_community_ids = set(range(len(h1_label_mapping)))
    if actual_community_ids != expected_community_ids:
        raise RuntimeError("H2-to-H1 community IDs are missing or duplicated")
    assembled_h1_nodes = sum(int(nodes.shape[0]) for nodes in h1_node_types)
    if assembled_h1_nodes != len(node_to_class):
        raise RuntimeError("H1 local/global node mapping is incomplete")

    # Get edges from h2 into a more useful [n1, n2] form
    # Sparse representation, (2 * n_nodes), E[:,i] is an edge [id1, id2]
    h2_edge_index, h2_edge_type = dense_to_sparse(h2_graph_adj)

    # Sample inter-h1 edges (Stage Three), this outputs a big set of networkx.Graphs
    glue_cfg, glue_model = get_glue_model(cfg, load_stage)
    (datalist, loader, batch_size, n_batches, remainder, pair_ids, glue_routing_audit) = (
        prepare_glue_dataset(
            cfg,
            glue_model,
            h1_adjs,
            h1_node_types,
            h2_edge_index,
            h2_edge_type,
            glue_batch_size,
            return_audit=True,
        )
    )
    routed_pairs = [tuple(sorted((int(left), int(right)))) for left, right in pair_ids]
    if len(routed_pairs) != len(set(routed_pairs)):
        raise RuntimeError("Original Glue received a duplicate community pair")
    expected_pairs = {
        (left, right)
        for left in range(sampled_h2_node_count)
        for right in range(left + 1, sampled_h2_node_count)
        if int(h2_graph_adj[left, right]) != 0
    }
    if set(routed_pairs) != expected_pairs:
        raise RuntimeError(
            "Original Glue pair routing differs from H2 present meta-edges: "
            f"expected={sorted(expected_pairs)}, actual={sorted(routed_pairs)}"
        )
    out_nx, glue_model_audit = get_inter_edges(
        cfg,
        glue_model,
        loader,
        n_batches,
        batch_size,
        remainder,
        pair_ids=pair_ids,
        return_audit=True,
    )

    # Use the pairs of connected graphs to produce one large sampled networkx.Graph
    G, cg, assembly_audit = build_from_components(
        h1_node_types,
        h1_adjs,
        out_nx,
        h1_label_mapping,
        node_to_class,
        pair_ids,
        strict_assertions=interface_cfg["strict_assertions"],
        return_audit=True,
    )
    if G.number_of_nodes() != assembled_h1_nodes:
        raise RuntimeError(
            "Glue changed the assembled node count: "
            f"before={assembled_h1_nodes}, after={G.number_of_nodes()}"
        )
    if nx.number_of_selfloops(G) != 0:
        raise RuntimeError("Final HiGGs graph contains self-loops")
    for community_id, adjacency in enumerate(h1_adjs):
        start = h1_label_mapping[community_id]["start_ind"]
        edge_index = torch.triu(adjacency, diagonal=1).nonzero()
        for local_left, local_right in edge_index.tolist():
            if not G.has_edge(start + local_left, start + local_right):
                raise RuntimeError("Original Glue modified an H1 intra-community edge")

    if interface_cfg["save_intermediates"]:
        intermediate_root = output.parent / "intermediates" / f"sample_{graph_number:03d}"
        (intermediate_root / "h1_full").mkdir(parents=True, exist_ok=True)
        (intermediate_root / "h1_used").mkdir(parents=True, exist_ok=True)
        with (intermediate_root / "h2_full.pkl").open("wb") as handle:
            pickle.dump(h2_full_nx, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with (intermediate_root / "h2_used.pkl").open("wb") as handle:
            pickle.dump(h2_used_nx, handle, protocol=pickle.HIGHEST_PROTOCOL)
        for community_id, graph in enumerate(h1_full_nx):
            with (intermediate_root / "h1_full" / f"community_{community_id:03d}.pkl").open(
                "wb"
            ) as handle:
                pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
        for community_id, graph in enumerate(h1_used_nx):
            with (intermediate_root / "h1_used" / f"community_{community_id:03d}.pkl").open(
                "wb"
            ) as handle:
                pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)

        audit_payload = {
            "sample_id": graph_number,
            "sampling_seed": interface_cfg["sampling_seed"],
            "model_checkpoints": {
                "h2": str(cfg.general.h2_model),
                "h1": str(cfg.general.h1_model),
                "glue": str(cfg.general.glue_model),
            },
            "model_families": {
                "h2": str(cfg.general.h2_model_family),
                "h1": str(cfg.general.h1_model_family),
                "glue": str(cfg.general.glue_model_family),
            },
            "model_stages": {"h2": 2, "h1": 1, "glue": 1.5},
            "model_runtime": {
                "h2": h2_audit["model"],
                "h1": h1_audit["model"],
                "glue": glue_model_audit["model"],
            },
            "interface_config": interface_cfg,
            "h2_raw_class_histogram": h2_audit["raw_class_histogram"],
            "h2": h2_audit,
            "h1_condition_histogram": h1_audit["condition_histogram_after_adapter"],
            "h1": h1_audit,
            "h2_present_pairs": [list(pair) for pair in sorted(expected_pairs)],
            "pairs_sent_to_glue": [list(pair) for pair in routed_pairs],
            "raw_h2_edge_class_histogram": glue_routing_audit["raw_h2_edge_type_histogram"],
            "glue_condition_histogram": glue_routing_audit[
                "glue_condition_histogram_after_adapter"
            ],
            "glue_training_y_histogram": glue_routing_audit["verified_glue_training_y_histogram"],
            "glue_training_cache": glue_routing_audit["glue_training_cache"],
            "glue_routing": glue_routing_audit,
            "glue_runtime": glue_model_audit,
            "assembly": assembly_audit,
            "all_assertions_passed": True,
        }
        write_json(intermediate_root / "interface_audit.json", audit_payload)

    with (output / f"sampled_graph_{graph_number}.pkl").open("xb") as handle:
        pickle.dump(G, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return G


def sample(project, device, paths, count=None, seed=None, output=None, intermediates=False):
    project.check_files("data", "saved_models")
    cfg = project.stage_config("h1", gpu=device == "gpu")
    cfg.general = OmegaConf.merge(cfg.general, project.cfg.sampling)
    cfg.general.name = project.name
    cfg.general.interface.glue_training_cache = str(project.cache("glue", "train"))
    cfg.general.interface.save_intermediates = intermediates
    count = cfg.general.samples_to_generate if count is None else count
    require(count > 0, "--count must be positive")
    cfg.general.samples_to_generate = count
    if seed is not None:
        cfg.general.sampling_seed = seed
    audit = audit_glue_training_cache(cfg.general.interface.glue_training_cache)
    require(
        audit["verified_present_class_index"] == cfg.general.interface.glue_present_class_index,
        "Glue class does not match the training cache",
    )
    paths = {s: Path(paths.get(s) or project.models / f"{s}.pt").resolve() for s in LEVELS}
    weights = {s: read_weights(project, s, p) for s, p in paths.items()}
    records = {}
    for stage, path in paths.items():
        cfg.general[stage + "_model"] = str(path)
        cfg.general[stage + "_model_family"] = project.stage_config(stage).model.family
        records[stage] = {
            "epoch": weights[stage]["epoch"],
            "sha256": sha256(path),
            "diffusion_steps": project.stage_config(stage).model.diffusion_steps,
        }
    out = new_run(project.name, "sample", output)
    samples = out / "samples"
    samples.mkdir()
    write_receipt(
        out / "recipe.json",
        dict(
            dataset=project.name,
            count=count,
            seed=cfg.general.sampling_seed,
            checkpoints=records,
            intermediates=intermediates,
            hierarchy_sha256=project.cfg.hierarchy_sha256,
        ),
    )
    print(f"Writing {count} graphs to {samples}", flush=True)
    # SBM initializes the three stages once before seeding. The two collection
    # recipes reinstantiate each denoiser when its stage is reached, in order.
    # Moving this across seed_sampling would change the random draws.
    shared = {}
    if project.name == "sbm":
        shared = {s: restore_model(project, s, weights=weights[s]) for s in LEVELS}

    def load_stage(request):
        stage = next(s for s, h in LEVELS.items() if float(request.dataset.h) == h)
        model = shared[stage] if shared else restore_model(project, stage, weights=weights[stage])
        runtime = copy.deepcopy(model.cfg)
        runtime.general = copy.deepcopy(request.general)
        runtime.general.test_only = str(paths[stage])
        return runtime, model

    seed_sampling(cfg.general.sampling_seed)
    hashes = {}
    for i in range(count):
        graph = sample_graph(cfg, load_stage, samples, i)
        require(
            len(graph) > 0
            and not graph.is_directed()
            and not graph.is_multigraph()
            and not nx.number_of_selfloops(graph),
            "Invalid generated graph",
        )
        f = samples / f"sampled_graph_{i}.pkl"
        hashes[f.name] = sha256(f)
        print(f"{i+1}/{count} | nodes={len(graph)} edges={graph.number_of_edges()}", flush=True)
    write_receipt(out / "samples.json", hashes)
    return samples
