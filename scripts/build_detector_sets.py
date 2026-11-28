"""Write the detector's split list, fixed val/test sets, counts and a sample grid (F1).

Val and test hold every clean frame of their tasks x every (kind, severity), corrupted once with
a fixed seed, so their metrics are reproducible. Train is only listed here: training corrupts
on the fly. Existing images are kept, so a rerun only fills in what is missing.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Running a script puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corruptions import KINDS, MAX_SEVERITY  # noqa: E402
from src.detector_data import (  # noqa: E402
    SPLIT_TASKS,
    fixed_corrupted,
    fixed_labels,
    list_frames,
    parse_frame_name,
)

LABEL_COLUMNS = ["path", "source", "task_id", "camera", "kind", "severity"]
LABEL_WIDTH, HEADER_HEIGHT = 130, 30


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/detector"))
    p.add_argument("--seed", type=int, default=595)
    p.add_argument("--grid", type=Path, default=Path("results/detector/val_grid.png"))
    p.add_argument(
        "--fixed-set",
        help="instead of the task splits, turn every frame in --clean into one fixed set with this "
        "name (for an out-of-distribution suite); written to <data>/<name>/",
    )
    p.add_argument("--clean", type=Path, help="clean frames folder (default: <data>/clean)")
    return p.parse_args()


def build_single_set(args: argparse.Namespace, clean: Path) -> None:
    """Build one fixed set from every frame in clean, with counts and a grid of its own."""
    frames = sorted(clean.glob("*.png"))
    if not frames:
        sys.exit(f"No clean frames in {clean}.")
    out_dir = args.data / args.fixed_set
    rows = build_fixed_set(frames, out_dir, args.seed)
    infos = [parse_frame_name(p.name) for p in frames]
    counts = {
        "clean": str(clean),
        "clean_frames": len(frames),
        "frames_per_camera": dict(sorted(Counter(i["camera"] for i in infos).items())),
        "tasks": sorted({i["task_id"] for i in infos}),
        "fixed_images": len(rows),
        "images_per_label": len(frames),
        "fixed_labels": len(fixed_labels()),
        "seed": args.seed,
    }
    (out_dir / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    args.grid.parent.mkdir(parents=True, exist_ok=True)
    grid = sample_grid(rows, out_dir, args.seed)
    cv2.imwrite(str(args.grid), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"grid: {args.grid}")


def read_rgb(path: Path) -> np.ndarray:
    """Read a PNG as HxWx3 uint8 RGB."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_fixed_set(frames: list[Path], out_dir: Path, seed: int) -> list[dict]:
    """Write every frame x every fixed label to out_dir/images and return the label rows."""
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, source in enumerate(frames):
        info = parse_frame_name(source.name)
        frame = None
        for kind, severity in fixed_labels():
            path = images / f"{source.stem}__{kind}_s{severity}.png"
            if not path.exists():
                frame = read_rgb(source) if frame is None else frame
                image = fixed_corrupted(frame, index, kind, severity, seed)
                cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            rows.append({
                "path": str(path.relative_to(out_dir)), "source": source.name,
                "task_id": info["task_id"], "camera": info["camera"],
                "kind": kind, "severity": severity,
            })
    with (out_dir / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def sample_grid(rows: list[dict], out_dir: Path, seed: int) -> np.ndarray:
    """Return a kind x severity grid drawn from the saved val images, each cell a random frame.

    Reading the saved files, rather than corrupting again, checks the images and labels on disk.
    """
    rng = np.random.default_rng(seed)
    blank = np.full((256, 256, 3), 30, np.uint8)
    header = np.full((HEADER_HEIGHT, LABEL_WIDTH + 256 * (MAX_SEVERITY + 1), 3), 30, np.uint8)
    for severity in range(MAX_SEVERITY + 1):
        _label(header, f"severity {severity}", LABEL_WIDTH + 256 * severity + 8, 21)
    lines = [header]
    for kind in KINDS:
        label = np.full((256, LABEL_WIDTH, 3), 30, np.uint8)
        _label(label, kind, 8, 128)
        cells = []
        for severity in range(MAX_SEVERITY + 1):
            matches = [r for r in rows if r["kind"] == kind and r["severity"] == severity]
            if not matches:
                cells.append(blank)
                continue
            row = matches[rng.integers(len(matches))]
            cell = read_rgb(out_dir / row["path"])
            _label(cell, f"{row['camera']} t{row['task_id']}", 6, 248)
            cells.append(cell)
        lines.append(np.hstack([label, *cells]))
    return np.vstack(lines)


def _label(image: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw white text with a dark outline, so it reads on light and dark frames."""
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)


def main() -> None:
    """List the splits, build the fixed sets, log counts and write the grid."""
    args = parse_args()
    clean = args.clean or args.data / "clean"
    if args.fixed_set:
        build_single_set(args, clean)
        return
    frames = {split: list_frames(clean, split) for split in SPLIT_TASKS}
    if not frames["train"] or not frames["val"] or not frames["test"]:
        sys.exit(f"Missing clean frames in {clean}. Run scripts/extract_clean_frames.py first.")

    with (args.data / "splits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "frame", "task_id", "camera"])
        for split, paths in frames.items():
            for path in paths:
                info = parse_frame_name(path.name)
                writer.writerow([split, path.name, info["task_id"], info["camera"]])

    counts = {}
    for split, paths in frames.items():
        cameras = Counter(parse_frame_name(p.name)["camera"] for p in paths)
        tasks = Counter(parse_frame_name(p.name)["task_id"] for p in paths)
        counts[split] = {
            "tasks": list(SPLIT_TASKS[split]),
            "clean_frames": len(paths),
            "frames_per_camera": dict(sorted(cameras.items())),
            "frames_per_task": {str(t): n for t, n in sorted(tasks.items())},
        }
    for split in ("val", "test"):
        rows = build_fixed_set(frames[split], args.data / split, args.seed)
        counts[split]["fixed_images"] = len(rows)
        counts[split]["images_per_label"] = len(frames[split])
        if split == "val":
            val_rows = rows
    counts["fixed_labels"] = len(fixed_labels())
    counts["seed"] = args.seed

    (args.data / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))

    args.grid.parent.mkdir(parents=True, exist_ok=True)
    grid = sample_grid(val_rows, args.data / "val", args.seed)
    cv2.imwrite(str(args.grid), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"grid: {args.grid}")


if __name__ == "__main__":
    main()
