"""CLI for training, sampling and evaluating HiGGs-Path."""

import argparse
from pathlib import Path

from higgs.project import DATASETS, LEVELS, Project


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m higgs", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("verify", "Verify file checksums, cached splits and pretrained models"),
        ("train", "Train a single denoiser from scratch"),
        ("sample", "Generate graphs with beta H2, conditional H1 and discrete Glue"),
        ("evaluate", "Compute Table 1 and Table 3 for a set of graphs"),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("dataset", choices=DATASETS + (("all",) if command == "verify" else ()))
        if command != "verify":
            sub.add_argument(
                "--output",
                type=Path,
                help="An unused output directory. Defaults to runs/<dataset>/...",
            )
        if command in ("train", "sample"):
            sub.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
        if command == "train":
            sub.add_argument("--stage", choices=tuple(LEVELS), default="h1")
            sub.add_argument(
                "--smoke", action="store_true", help="Two optimizer steps and validation"
            )
            sub.add_argument(
                "--resume",
                type=Path,
                help="Interrupted training run containing checkpoints/last.ckpt",
            )
        if command == "sample":
            for stage in LEVELS:
                sub.add_argument("--" + stage, type=Path, help=f"Use a custom {stage}.pt")
            sub.add_argument("--count", type=int, help="Defaults to the test set size")
            sub.add_argument("--seed", type=int, help="Defaults to the preset sampling seed")
            sub.add_argument(
                "--intermediates",
                action="store_true",
                help="Save community graphs and assembly details",
            )
        if command == "evaluate":
            sub.add_argument(
                "--samples", type=Path, help="Directory of sampled_graph_<i>.pkl files"
            )
            sub.add_argument(
                "--check", action="store_true", help="Compare with the bundled Table 1 and Table 3"
            )
            sub.add_argument(
                "--preview", action="store_true", help="Allow a partial sample set for diagnostics"
            )
        if command == "verify":
            sub.add_argument("--files-only", action="store_true", help="Skip torch model loading")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "verify":
        from higgs.verify import verify

        for name in DATASETS if args.dataset == "all" else [args.dataset]:
            verify(Project(name), args.files_only)
        return
    project = Project(args.dataset)
    if args.command == "evaluate":
        from higgs.evaluate import evaluate

        evaluate(project, args.samples, args.output, args.check, args.preview)
        return
    import torch

    device = args.device
    if device == "auto":
        device = "gpu" if torch.cuda.is_available() else "cpu"
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(1)
    if args.command == "train":
        from higgs.train import train

        train(project, args.stage, device, args.output, args.smoke, args.resume)
    else:
        from higgs.sample import sample

        paths = {s: getattr(args, s) for s in LEVELS}
        sample(project, device, paths, args.count, args.seed, args.output, args.intermediates)


if __name__ == "__main__":
    main()
