"""Command line: ``svvision {train,scale,merge,baselines,plot}``."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

DEFAULT_RESULTS = "results"


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", default=None, help="Where CIFAR-100 is downloaded (default ./data).")
    p.add_argument("--output-dir", default=None, help="Where checkpoints go (default ./runs).")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS, help="Where result JSON goes.")


def cmd_train(args) -> None:
    from svvision.engine import ExperimentConfig, append_result, run_experiment

    # Load everything first, so a bad config fails before any training. One seed of
    # every config finishes before the next seed starts, so a stopped batch is still useful.
    cfgs = [ExperimentConfig.from_file(config, epochs=args.epochs, batch_size=args.batch_size,
                                       seed=seed, val_size=args.val_size,
                                       data_root=args.data_root, output_dir=args.output_dir)
            for seed in args.seed or [None] for config in args.config]
    for cfg in cfgs:
        _, summary = run_experiment(cfg)
        print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "history"}))
        append_result(summary, Path(args.results_dir) / "runs.json")


def cmd_scale(args) -> None:
    from svvision.analysis import evaluate_spectral_scaling
    from svvision.data import get_cifar100_loaders
    from svvision.engine import load_compact_checkpoint, pick_device

    model, cfg = load_compact_checkpoint(args.checkpoint)
    model.to(pick_device())
    *_, testloader = get_cifar100_loaders(args.batch_size, root=args.data_root or cfg.data_root)
    acc = evaluate_spectral_scaling(model, testloader, scales=args.scales)
    out = {"checkpoint": cfg.name, "accuracy_by_scale": {str(s): a for s, a in acc.items()}}
    _write_json(out, Path(args.results_dir) / "scaling.json")


def cmd_merge(args) -> None:
    from svvision.analysis import merge_spectral_shifts, splice_head_rows
    from svvision.data import get_cifar100_loaders
    from svvision.engine import (
        ExperimentConfig,
        append_result,
        evaluate_accuracy,
        pick_device,
        run_experiment,
    )

    half = args.num_classes // 2
    base = ExperimentConfig(method="svvision", subset="all", epochs=args.epochs,
                            batch_size=args.batch_size, num_classes=args.num_classes,
                            seed=args.seed, val_size=args.val_size)
    for key in ("data_root", "output_dir"):
        if getattr(args, key):
            setattr(base, key, getattr(args, key))
    cfg_a = dataclasses.replace(base, name="svvision_splitA", class_range=(0, half))
    cfg_b = dataclasses.replace(base, name="svvision_splitB", class_range=(half, args.num_classes))
    device = pick_device()
    model_a, sum_a = run_experiment(cfg_a, device)
    model_b, sum_b = run_experiment(cfg_b, device)
    for s in (sum_a, sum_b):
        append_result(s, Path(args.results_dir) / "runs.json")

    merged = merge_spectral_shifts(model_a, model_b, alpha=args.alpha)
    splice_head_rows(merged, model_b, slice(half, args.num_classes))

    *_, testloader = get_cifar100_loaders(args.batch_size, root=base.data_root)
    out = {
        "alpha": args.alpha,
        "seed": args.seed,
        "val_size": args.val_size,
        "split_a_on_all_classes": round(evaluate_accuracy(model_a, testloader), 2),
        "split_b_on_all_classes": round(evaluate_accuracy(model_b, testloader), 2),
        "merged_on_all_classes": round(evaluate_accuracy(merged, testloader), 2),
    }
    print(json.dumps(out, indent=2))
    _write_json(out, Path(args.results_dir) / "merge.json")


def cmd_baselines(args) -> None:
    from svvision.baselines import run_classical_baselines

    out = run_classical_baselines(args.batch_size, data_root=args.data_root or "./data")
    _write_json(out, Path(args.results_dir) / "baselines.json")


def cmd_plot(args) -> None:
    from svvision.plots import make_all

    for path in make_all(args.results_dir, args.out_dir):
        print("wrote", path)


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    print("wrote", path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="svvision", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train one or more configs and append results.")
    p.add_argument("config", nargs="+", help="YAML files in configs/.")
    p.add_argument("--epochs", type=int, default=None, help="Override the config's epochs.")
    p.add_argument("--batch-size", type=int, default=None, help="Override the config's batch size.")
    p.add_argument("--seed", type=int, nargs="+", default=None,
                   help="One or more seeds; every config is trained once per seed.")
    p.add_argument("--val-size", type=int, default=None,
                   help="Training images held out to choose the epoch (default 5000).")
    _add_common(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("scale", help="Evaluate a SVVision checkpoint at several shift scales.")
    p.add_argument("checkpoint", help="A .pt file written by `svvision train`.")
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.8, 1.0, 1.2, 1.5, 2.0])
    p.add_argument("--batch-size", type=int, default=128)
    _add_common(p)
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("merge", help="Split-CIFAR-100: train two halves, merge their shifts.")
    p.add_argument("--alpha", type=float, default=None,
                   help="Interpolate in [0, 1]; omit to add the shifts.")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=int, default=5000,
                   help="Training images held out to choose the epoch.")
    _add_common(p)
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("baselines", help="k-NN and logistic regression on frozen ViT features.")
    p.add_argument("--batch-size", type=int, default=128)
    _add_common(p)
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("plot", help="Redraw the README figures from results/.")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    p.add_argument("--out-dir", default="docs/figures")
    p.set_defaults(func=cmd_plot)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
