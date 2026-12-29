"""Figures for the README, drawn from the JSON files in ``results/``."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Colour follows the method family; markers repeat it so colour is never the only cue.
FAMILY = {
    "svvision": ("#257de0", "o", "SVVision"),
    "lora": ("#f47230", "s", "LoRA"),
    "full_ft": ("#00a888", "D", "Full fine-tune"),
    "linear_probe": ("#8c8c8c", "^", "Linear probe"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _label(run: dict) -> str:
    if run["method"] == "lora":
        return f"LoRA r={run['lora_rank']}"
    if run["method"] == "svvision":
        return "SVVision" if run["subset"] == "all" else f"SVVision ({run['subset']} only)"
    return FAMILY[run["method"]][2]


def _human(x, _=None) -> str:
    for div, unit in ((1e6, "M"), (1e3, "K")):
        if x >= div:
            return f"{x / div:.3g}{unit}"
    return f"{x:g}"


def _accuracy(run: dict) -> float:
    return run["test_top1_acc"] if "test_top1_acc" in run else run["best_top1_acc"]


def comparable_runs(runs: list[dict], log=print) -> list[dict]:
    """The runs that belong in one figure.

    Leaves out the Split-CIFAR halves. Runs that chose the epoch on validation
    images are not comparable with older ones that chose it on the test set, so
    once any of the former exist only they are drawn. A repeated (name, seed)
    counts once: the latest run wins.
    """
    runs = [r for r in runs if not r.get("class_range")]
    validated = [r for r in runs if r.get("val_size")]
    if validated and len(validated) < len(runs):
        log(f"Skipping {len(runs) - len(validated)} run(s) without a validation split.")
    return list({(r["name"], r.get("seed", 42)): r for r in validated or runs}.values())


def _by_name(runs: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(run["name"], []).append(run)
    return groups


def _mean_std(values) -> tuple[float, float]:
    """Mean and sample standard deviation across seeds (0 for a single seed)."""
    values = list(values)
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _pct(mean: float, std: float, n: int) -> str:
    return f"{mean:.1f} ± {std:.1f}%" if n > 1 else f"{mean:.1f}%"


def plot_accuracy_vs_params(runs: list[dict], path: Path) -> None:
    """Accuracy against trainable backbone parameters (log scale), full-rank runs only."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    offsets = {"SVVision (mlp only)": (8, -12), "SVVision (attn only)": (17, -5),
               "SVVision": (8, -4), "LoRA r=1": (8, 0), "LoRA r=8": (-9, -3), "Full fine-tune": (-8, 7)}
    seen = set()
    for group in _by_name(runs).values():
        run = group[0]
        if run["top_k"] is not None:
            continue
        acc, std = _mean_std(map(_accuracy, group))
        color, marker, family = FAMILY[run["method"]]
        x = max(run["backbone_params"], 1)
        if len(group) > 1:
            ax.errorbar(x, acc, yerr=std, color=color, capsize=3, linewidth=1.5, zorder=2)
        ax.scatter(x, acc, s=64, color=color, marker=marker, zorder=3,
                   edgecolor="white", linewidth=1.5,
                   label=family if family not in seen else None)
        seen.add(family)
        name = _label(run)
        dx, dy = offsets.get(name, (8, -4))
        ax.annotate(f"{name}  {_pct(acc, std, len(group))}", (x, acc),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha="right" if dx < 0 else "left")
    ax.set_xscale("symlog", linthresh=1e3)
    ax.set_xlim(-250, 3e8)
    ax.set_xticks([0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    ax.xaxis.set_major_formatter(FuncFormatter(_human))
    ax.set_xlabel("Trainable backbone parameters (log scale; head excluded)")
    ax.set_ylabel("CIFAR-100 test top-1 (%)")
    ax.set_title("Accuracy vs. trainable backbone parameters")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(runs: list[dict], path: Path) -> None:
    """Test accuracy per epoch for the four headline runs (mean, with a ±1 std band)."""
    keep = ["full_ft", "lora_r8", "svvision_all", "linear_probe"]
    by_name = _by_name([r for r in runs if "history" in r])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in keep:
        group = by_name.get(name)
        if not group:
            continue
        run = group[0]
        color, marker, _ = FAMILY[run["method"]]
        stats = [_mean_std(accs) for accs in zip(*(r["history"]["test_acc"] for r in group))]
        acc, std = [m for m, _ in stats], [s for _, s in stats]
        epochs = range(1, len(acc) + 1)
        if len(group) > 1:
            ax.fill_between(epochs, [m - s for m, s in stats], [m + s for m, s in stats],
                            color=color, alpha=0.15, linewidth=0)
        ax.plot(epochs, acc, color=color, marker=marker, markersize=6, linewidth=2,
                markeredgecolor="white", label=_label(run))
        dy = -7 if run["method"] == "lora" else (4 if run["method"] == "full_ft" else 0)
        ax.annotate(f"{_label(run)}  {_pct(acc[-1], std[-1], len(group))}", (len(acc), acc[-1]),
                    xytext=(8, dy), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(1, 6))
    ax.set_xlim(0.8, 6.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CIFAR-100 test top-1 (%)")
    ax.set_title("Test accuracy by epoch")
    fig.savefig(path)
    plt.close(fig)


def plot_scaling(scaling: dict, path: Path) -> None:
    """Accuracy when the learned shifts are scaled by s at inference."""
    items = sorted((float(s), a) for s, a in scaling["accuracy_by_scale"].items())
    xs, ys = zip(*items)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xs, ys, color=FAMILY["svvision"][0], marker="o", markersize=6, linewidth=2,
            markeredgecolor="white")
    for x, y in items:
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.axvline(1.0, color=TEXT_2, linewidth=1, linestyle=":")
    ax.set_xticks(xs)
    ax.set_ylim(min(ys) - 2, max(ys) + 2)
    ax.set_xlabel("Shift scale s at inference  (s = 1 is how it was trained)")
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Scaling the spectral shift without retraining")
    fig.savefig(path)
    plt.close(fig)


def plot_topk(runs: list[dict], path: Path) -> None:
    """Accuracy when only the top-k singular values of each matrix are kept."""
    pts = []
    for group in _by_name(runs).values():
        run = group[0]
        if run["method"] == "svvision" and run["subset"] == "all":
            acc, std = _mean_std(map(_accuracy, group))
            pts.append((run["top_k"] or 768, acc, run["backbone_params"], std, len(group)))
    pts.sort()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = [f"k={k}" + (" (full)" if k == 768 else "") for k, *_ in pts]
    bars = ax.bar(labels, [p[1] for p in pts], width=0.5, color=FAMILY["svvision"][0])
    for bar, (_, a, p, std, n) in zip(bars, pts):
        x = bar.get_x() + bar.get_width() / 2
        if n > 1:
            ax.errorbar(x, a, yerr=std, color=TEXT, capsize=3, linewidth=1)
        ax.annotate(f"{_pct(a, std, n)}\n{_human(p)} params", (x, a + std),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5,
                    color=TEXT)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Truncated SVD: keeping the top-k singular values")
    fig.savefig(path)
    plt.close(fig)


def make_all(results_dir: str | Path = "results", out_dir: str | Path = "docs/figures") -> list[Path]:
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    runs_file = results_dir / "runs.json"
    if runs_file.exists():
        runs = comparable_runs(json.loads(runs_file.read_text()))
        for fn, name in ((plot_accuracy_vs_params, "accuracy_vs_params.png"),
                         (plot_training_curves, "training_curves.png"),
                         (plot_topk, "topk_ablation.png")):
            fn(runs, out_dir / name)
            written.append(out_dir / name)
    scaling_file = results_dir / "scaling.json"
    if scaling_file.exists():
        plot_scaling(json.loads(scaling_file.read_text()), out_dir / "spectral_scaling.png")
        written.append(out_dir / "spectral_scaling.png")
    return written
