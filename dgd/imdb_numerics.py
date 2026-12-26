"""Same-draw numerical fallbacks for the documented IMDB H1 failures."""

import copy

import torch

from dgd.diffusion.diffusion_utils import assert_correctly_masked
from dgd.diffusion.extra_features import EigenFeatures
from dgd.models.transformer_model import NodeEdgeBlock
from dgd.utils import PlaceHolder


class IMDBSpectrum(EigenFeatures):
    """Preserve valid GPU features; recompute a failed graph's whole eigensystem."""

    def __call__(self, noisy_data):
        edges = noisy_data["E_t"]
        if not edges.is_cuda:
            return super().__call__(noisy_data)
        mask = noisy_data["node_mask"]
        try:
            outputs = super().__call__(noisy_data)
        except torch.linalg.LinAlgError:
            # A failed batched decomposition supplies no outputs to retain.
            outputs = None
            bad = torch.ones(mask.size(0), dtype=torch.bool, device=mask.device)
        else:
            bad = torch.stack(
                [~torch.isfinite(value).flatten(1).all(dim=1) for value in outputs]
            ).any(dim=0)
            if not bad.any():
                return outputs

        cpu_edges = edges[bad].cpu()
        if not torch.isfinite(cpu_edges).all():
            raise FloatingPointError("Nonfinite IMDB spectral adjacency")
        restored = super().__call__({"E_t": cpu_edges, "node_mask": mask[bad].cpu()})
        if not all(torch.isfinite(value).all() for value in restored):
            raise FloatingPointError("CPU replay of IMDB spectral features was nonfinite")
        print(f"IMDB_SPECTRUM_CPU_REPLAY graphs={cpu_edges.size(0)}", flush=True)
        if outputs is None:
            return tuple(value.to(edges.device) for value in restored)
        result = tuple(value.clone() for value in outputs)
        for value, replacement in zip(result, restored):
            value[bad] = replacement.to(value)
        return result


def is_known_edge_failure(error):
    """Match the original 4-node attention assertion, including its tensor identity."""
    trace = error.__traceback__
    while trace and trace.tb_next:
        frame, following = trace.tb_frame, trace.tb_next.tb_frame
        if (
            frame.f_code is NodeEdgeBlock.forward.__code__
            and following.f_code is assert_correctly_masked.__code__
        ):
            edge = frame.f_locals.get("newE")
            if (
                edge is following.f_locals.get("variable")
                and edge is not None
                and edge.shape == (1, 4, 4, 64)
                and torch.isnan(edge).all()
            ):
                return True
        trace = trace.tb_next
    return False


def replay_validation_forward(backbone, X, E, y, mask, kwargs):
    """Replay just the evaluation-mode neural forward, including fusion adjacency."""
    inputs = tuple(value.detach().cpu() for value in (X, E, y, mask))
    cpu_model = copy.deepcopy(backbone).cpu().eval()
    cpu_model.imdb_validation_tail = False
    if not all(torch.isfinite(v).all() for v in (*inputs, *cpu_model.state_dict().values())):
        raise FloatingPointError("Nonfinite IMDB Transformer inputs or parameters")
    cpu_kwargs = {k: v.cpu() for k, v in kwargs.items()}
    result = cpu_model(*inputs, **cpu_kwargs)
    outputs = (result.X, result.E, result.y)
    if not all(torch.isfinite(v).all() for v in outputs):
        raise FloatingPointError("CPU replay of IMDB validation predictions was nonfinite")
    print("IMDB_VALIDATION_CPU_REPLAY finite_inputs=1 nodes=4", flush=True)
    return PlaceHolder(*(v.to(X.device) for v in outputs))
