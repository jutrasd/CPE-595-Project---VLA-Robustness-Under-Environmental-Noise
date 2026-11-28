"""Rerun the clean libero_object baseline episodes and save raw frames for the detector (F1).

The baseline only saved one video, and mp4 compression would add artifacts the detector could
learn instead of the corruptions, so frames are saved losslessly here. Same checkpoint, seeds
and init states as configs/clean_baseline.yaml, and each outcome is checked against that CSV.
Resumable: episodes already listed in <out>/episodes.csv are skipped.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

# Running a script puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Importing this also sets MUJOCO_GL, which has to happen before anything imports MuJoCo.
from src.detector_data import frame_name  # noqa: E402
from src.evaluate import RunConfig, Setting, _load, episode_seed, run_episode  # noqa: E402

COLUMNS = ["task_id", "init_state", "seed", "success", "steps", "frames_saved", "baseline_success"]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="HuggingFaceVLA/smolvla_libero")
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init-states", type=int, nargs="+", default=[0, 1])
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--stride", type=int, default=2, help="save every Nth step")
    p.add_argument("--baseline", type=Path, default=Path("results/clean_baseline/episodes.csv"))
    p.add_argument("--out", type=Path, default=Path("data/detector/clean"))
    return p.parse_args()


def read_rows(path: Path) -> list[dict]:
    """Return a CSV's rows, or none if it doesn't exist."""
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def append(path: Path, row: dict) -> None:
    """Append one row and force it to disk, so a crash loses at most the current episode."""
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def main() -> None:
    """Run each missing episode, save every stride-th frame per camera, and log the outcome."""
    args = parse_args()
    import cv2

    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "episodes.csv"
    done = {(int(r["task_id"]), int(r["init_state"])) for r in read_rows(log)}
    baseline = {
        (int(r["task_id"]), int(r["init_state"])): int(r["success"]) for r in read_rows(args.baseline)
    }
    todo = [(t, i) for t in args.task_ids for i in args.init_states if (t, i) not in done]
    print(f"{len(done)} episodes already extracted; {len(todo)} to run.")
    if not todo:
        return

    config = RunConfig(
        checkpoint=args.checkpoint,
        suite=args.suite,
        task_ids=tuple(args.task_ids),
        init_states=tuple(args.init_states),
        seed=args.seed,
        n_action_steps=args.n_action_steps,
    )
    _, _, envs, policy, pre, post, env_pre, env_post, cameras = _load(config)
    clean = Setting("none", 0, "both")

    for task_id in args.task_ids:
        episodes = [(t, i) for t, i in todo if t == task_id]
        for _, init_state in episodes:
            seed = episode_seed(args.seed, task_id, init_state)
            success, steps, frames = run_episode(
                envs[task_id], policy, (pre, post, env_pre, env_post), cameras, clean,
                init_state, seed, record=True,
            )
            saved = 0
            for step in range(0, len(frames), args.stride):
                # Recorded frames are agentview | wrist side by side, already upright.
                for camera, view in zip(("agentview", "wrist"), np.hsplit(frames[step], 2)):
                    path = args.out / frame_name(task_id, init_state, step, camera)
                    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(view), cv2.COLOR_RGB2BGR))
                    saved += 1
            expected = baseline.get((task_id, init_state), "")
            append(log, {
                "task_id": task_id, "init_state": init_state, "seed": seed,
                "success": int(success), "steps": steps, "frames_saved": saved,
                "baseline_success": expected,
            })
            match = "matches baseline" if expected == int(success) else f"BASELINE WAS {expected}"
            print(f"task {task_id} init {init_state}: success {int(success)} in {steps} steps, "
                  f"{saved} frames ({match})", flush=True)
        if episodes:
            envs[task_id].close()


if __name__ == "__main__":
    main()
