"""Train the degradation detector on corrupted LIBERO frames (F2).

Logs train and validation loss and accuracy per epoch to results/detector/history.csv, and
keeps the checkpoint with the best validation loss in models/detector.pt. Training takes
minutes, so it restarts from scratch instead of resuming.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

# Running a script puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.detector import Detector, FixedSet, TrainSet, decide, save_detector  # noqa: E402
from src.detector_data import list_frames  # noqa: E402

HISTORY_COLUMNS = [
    "epoch", "train_loss", "train_kind_acc", "train_severity_acc",
    "val_loss", "val_kind_acc", "val_severity_acc", "val_severity_within1", "seconds",
]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/detector"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--repeats", type=int, default=4, help="times each clean frame appears per epoch")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=595)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("models/detector.pt"))
    p.add_argument("--history", type=Path, default=Path("results/detector/history.csv"))
    return p.parse_args()


def run_epoch(model, loader, device, optimizer=None) -> dict:
    """Run one pass; train if an optimizer is given. Returns mean loss and accuracies."""
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    model.train(optimizer is not None)
    totals = {"loss": 0.0, "kind": 0, "severity": 0, "within1": 0, "n": 0}
    with torch.set_grad_enabled(optimizer is not None):
        for images, kinds, severities in loader:
            images, kinds, severities = images.to(device), kinds.to(device), severities.to(device)
            kind_logits, severity_logits = model(images)
            # Sum of the two cross-entropies, averaged over the batch.
            loss = (loss_fn(kind_logits, kinds) + loss_fn(severity_logits, severities)) / len(images)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            kind_pred, severity_pred = decide(kind_logits.detach(), severity_logits.detach())
            totals["loss"] += loss.item() * len(images)
            totals["kind"] += (kind_pred == kinds).sum().item()
            totals["severity"] += (severity_pred == severities).sum().item()
            totals["within1"] += ((severity_pred - severities).abs() <= 1).sum().item()
            totals["n"] += len(images)
    n = totals["n"]
    return {
        "loss": totals["loss"] / n, "kind_acc": totals["kind"] / n,
        "severity_acc": totals["severity"] / n, "within1": totals["within1"] / n,
    }


def main() -> None:
    """Train for the given epochs and keep the checkpoint with the lowest validation loss."""
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA is not available. Check `uname -r` and docs/SETUP_NOTES.md, or pass --device cpu.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_set = TrainSet(list_frames(args.data / "clean", "train"), repeats=args.repeats)
    val_set = FixedSet(args.data / "val")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=generator, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(val_set, batch_size=128, num_workers=args.workers, pin_memory=True)
    print(f"train: {len(train_set.frames)} clean frames x {args.repeats} = {len(train_set)} samples/epoch; "
          f"val: {len(val_set)} fixed images")

    model = Detector(pretrained=True).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.history.parent.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    with args.history.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train = run_epoch(model, train_loader, args.device, optimizer)
            val = run_epoch(model, val_loader, args.device)
            seconds = time.perf_counter() - start
            writer.writerow({
                "epoch": epoch, "train_loss": round(train["loss"], 4),
                "train_kind_acc": round(train["kind_acc"], 4),
                "train_severity_acc": round(train["severity_acc"], 4),
                "val_loss": round(val["loss"], 4), "val_kind_acc": round(val["kind_acc"], 4),
                "val_severity_acc": round(val["severity_acc"], 4),
                "val_severity_within1": round(val["within1"], 4), "seconds": round(seconds, 1),
            })
            f.flush()
            saved = ""
            if val["loss"] < best:
                best = val["loss"]
                save_detector(model, str(args.out), epoch=epoch, val_loss=val["loss"], seed=args.seed,
                              repeats=args.repeats, lr=args.lr, batch_size=args.batch_size)
                saved = " (saved)"
            print(f"epoch {epoch}: train loss {train['loss']:.3f} kind {train['kind_acc']:.3f} "
                  f"sev {train['severity_acc']:.3f} | val loss {val['loss']:.3f} kind {val['kind_acc']:.3f} "
                  f"sev {val['severity_acc']:.3f} sev±1 {val['within1']:.3f} | {seconds:.0f}s{saved}",
                  flush=True)
    print(f"best val loss {best:.4f}; weights in {args.out}")


if __name__ == "__main__":
    main()
