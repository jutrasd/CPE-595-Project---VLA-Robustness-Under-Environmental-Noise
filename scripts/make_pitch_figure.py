"""Write a clean vs. severity-5 side-by-side of one LIBERO-Object frame, for the final pitch."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Running a script puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corruptions import corrupt  # noqa: E402

SCALE = 2  # 256 px frames are small on a slide; nearest-neighbor keeps the pixels honest
BAND = 56


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("app/assets/sample_object_agentview.png"))
    p.add_argument("--kind", default="motion_blur")
    p.add_argument("--severity", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="same seed as scripts/frame_grid.py")
    p.add_argument("--output", type=Path, default=Path("results/pitch/clean_vs_motion_blur_s5.png"))
    return p.parse_args()


def panel(image: np.ndarray, label: str) -> np.ndarray:
    """Upscale a frame and put its label in a white band underneath."""
    big = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    band = np.full((BAND, big.shape[1], 3), 255, np.uint8)
    size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(band, label, ((big.shape[1] - size[0]) // 2, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([big, band])


def main() -> None:
    """Corrupt the frame once and write the labeled pair."""
    args = parse_args()
    frame = cv2.cvtColor(cv2.imread(str(args.input)), cv2.COLOR_BGR2RGB)
    degraded = corrupt(frame, args.kind, args.severity, np.random.default_rng(args.seed))
    name = args.kind.replace("_", " ").capitalize()
    gap = np.full((frame.shape[0] * SCALE + BAND, 16, 3), 255, np.uint8)
    pair = np.hstack([panel(frame, "Clean"), gap, panel(degraded, f"{name}, severity {args.severity}")])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    print(f"wrote {args.output} ({pair.shape[1]}x{pair.shape[0]})")


if __name__ == "__main__":
    main()
