"""Evaluate the trained detector once on the test split, and plot the training curves (F2).

Writes results/detector/metrics.json, confusion_kind.png and curves.png. The test split should
be touched once, so this refuses to overwrite existing test metrics unless --again is given.
With --split <name>, evaluates another fixed set in <data>/<name>/ (e.g. the out-of-distribution
libero_spatial set) and writes metrics_<name>.json, confusion_kind_<name>.png and
predictions_<name>.csv instead.
"""

import argparse
import json
import sys
from pathlib import Path

# Running a script puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.corruptions import KINDS  # noqa: E402
from src.detector import FixedSet, N_SEVERITIES, decide, load_detector  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/detector.pt")
    p.add_argument("--data", type=Path, default=Path("data/detector"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=Path("results/detector"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--again", action="store_true", help="overwrite existing test metrics")
    return p.parse_args()


def predict_all(model, dataset, device) -> pd.DataFrame:
    """Return the dataset's labels with predicted kind and severity columns added."""
    loader = DataLoader(dataset, batch_size=128, num_workers=6)
    kinds, severities = [], []
    model.to(device).eval()
    with torch.no_grad():
        for images, _, _ in loader:
            kind, severity = decide(*model(images.to(device)))
            kinds += kind.tolist()
            severities += severity.tolist()
    frame = dataset.labels.copy()
    frame["pred_kind"] = [KINDS[k] for k in kinds]
    frame["pred_severity"] = severities
    return frame


def summarize(df: pd.DataFrame) -> dict:
    """Return kind accuracy, exact and within-1 severity accuracy for a set of predictions."""
    error = (df["pred_severity"] - df["severity"]).abs()
    return {
        "n": len(df),
        "kind_acc": round(float((df["pred_kind"] == df["kind"]).mean()), 4),
        "severity_acc": round(float((error == 0).mean()), 4),
        "severity_within1": round(float((error <= 1).mean()), 4),
    }


def plot_confusion(df: pd.DataFrame, path: Path, split: str) -> np.ndarray:
    """Plot a row-normalized kind confusion matrix with counts, and return the counts."""
    counts = pd.crosstab(df["kind"], df["pred_kind"]).reindex(index=KINDS, columns=KINDS, fill_value=0)
    rates = counts.to_numpy() / counts.to_numpy().sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(KINDS)):
        for j in range(len(KINDS)):
            color = "white" if rates[i, j] > 0.5 else "black"
            ax.text(j, i, f"{rates[i, j]:.0%}\n({counts.iat[i, j]})", ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_xticks(range(len(KINDS)), KINDS, rotation=30, ha="right")
    ax.set_yticks(range(len(KINDS)), KINDS)
    ax.set_xlabel("predicted kind")
    ax.set_ylabel("true kind")
    ax.set_title(f"Detector kind confusion, {split} (row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return counts.to_numpy()


def plot_curves(history: pd.DataFrame, path: Path) -> None:
    """Plot train and validation loss and accuracy per epoch, marking the kept epoch."""
    best = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 3.8))
    loss_ax.plot(history["epoch"], history["train_loss"], "o-", label="train")
    loss_ax.plot(history["epoch"], history["val_loss"], "s-", label="validation")
    loss_ax.set_ylabel("loss (kind CE + severity CE)")
    for column, label, marker in [
        ("train_kind_acc", "train kind", "o-"), ("val_kind_acc", "val kind", "s-"),
        ("train_severity_acc", "train severity", "o--"), ("val_severity_acc", "val severity", "s--"),
        ("val_severity_within1", "val severity ±1", "^:"),
    ]:
        acc_ax.plot(history["epoch"], history[column], marker, label=label)
    acc_ax.set_ylabel("accuracy")
    acc_ax.set_ylim(0, 1.02)
    for ax in (loss_ax, acc_ax):
        ax.axvline(best, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    loss_ax.set_title(f"Loss (kept epoch {best}, dotted)")
    acc_ax.set_title("Accuracy (train is on on-the-fly samples)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Predict the split once, then write metrics, the confusion matrix and the curves."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / ("metrics.json" if args.split == "test" else f"metrics_{args.split}.json")
    # Held-out sets (test, and out-of-distribution suites) are evaluated once; val may be rerun.
    if args.split != "val" and metrics_path.exists() and not args.again:
        sys.exit(f"{metrics_path} exists: {args.split} has been evaluated. Pass --again to redo it.")
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    model = load_detector(args.model)
    info = torch.load(args.model, map_location="cpu", weights_only=True)["info"]
    df = predict_all(model, FixedSet(args.data / args.split), args.device)
    df.to_csv(args.out / f"predictions_{args.split}.csv", index=False)

    corrupted = df[df["kind"] != "none"]
    metrics = {
        "split": args.split,
        "checkpoint": {"path": args.model, **info},
        "chance": {"kind": round(1 / len(KINDS), 4), "severity": round(1 / N_SEVERITIES, 4)},
        "overall": summarize(df),
        "per_kind": {k: summarize(df[df["kind"] == k]) for k in KINDS},
        "per_camera": {c: summarize(g) for c, g in df.groupby("camera")},
        # Kind accuracy by severity shows where kinds get confused (expected: blur at severity 1).
        "kind_acc_by_severity": {
            int(s): round(float((g["pred_kind"] == g["kind"]).mean()), 4)
            for s, g in corrupted.groupby("severity")
        },
        "kind_acc_by_kind_and_severity": {
            k: {int(s): round(float((g["pred_kind"] == k).mean()), 4) for s, g in kg.groupby("severity")}
            for k, kg in corrupted.groupby("kind")
        },
    }
    suffix = "" if args.split == "test" else f"_{args.split}"
    label = "test split" if args.split == "test" else args.split
    counts = plot_confusion(df, args.out / f"confusion_kind{suffix}.png", label)
    metrics["confusion_kind_counts"] = {"rows_true_cols_pred": list(KINDS), "counts": counts.tolist()}

    history_path = args.out / "history.csv"
    if history_path.exists():
        plot_curves(pd.read_csv(history_path), args.out / "curves.png")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: metrics[k] for k in ("chance", "overall", "per_kind", "kind_acc_by_severity")}, indent=2))
    print(f"wrote {metrics_path}")


if __name__ == "__main__":
    main()
