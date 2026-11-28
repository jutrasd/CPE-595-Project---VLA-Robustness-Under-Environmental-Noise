"""Splits, labels and corrupted samples for the degradation detector (F1).

Clean frames live in data/detector/clean/ as task{TT}_init{I}_step{SSS}_{camera}.png, upright,
at the native 256x256. Corruption always happens at that resolution, because the severity
parameters were tuned there; resizing for the model is left to the model's own preprocessing.
"""

import re
from pathlib import Path

import numpy as np

from src.corruptions import KINDS, MAX_SEVERITY, corrupt

# Split by task, not by frame: frames from one episode are near-duplicates, so a frame-level
# split would put the same scene in train and test.
SPLIT_TASKS = {"train": (0, 1, 2, 3, 4, 5, 6), "val": (7,), "test": (8, 9)}
NONE_PROBABILITY = 0.2
CORRUPTED_KINDS = tuple(k for k in KINDS if k != "none")

_FRAME_NAME = re.compile(r"task(\d+)_init(\d+)_step(\d+)_(agentview|wrist)\.png")


def frame_name(task_id: int, init_state: int, step: int, camera: str) -> str:
    """Return the file name for one clean frame."""
    return f"task{task_id:02d}_init{init_state}_step{step:03d}_{camera}.png"


def parse_frame_name(name: str) -> dict:
    """Return task_id, init_state, step and camera from a clean frame's file name."""
    match = _FRAME_NAME.fullmatch(Path(name).name)
    if match is None:
        raise ValueError(f"Not a clean frame name: {name!r}")
    task, init, step, camera = match.groups()
    return {"task_id": int(task), "init_state": int(init), "step": int(step), "camera": camera}


def split_of(task_id: int) -> str:
    """Return the split a task belongs to."""
    for split, tasks in SPLIT_TASKS.items():
        if task_id in tasks:
            return split
    raise ValueError(f"Task {task_id} is in no split.")


def list_frames(clean_dir: Path, split: str) -> list[Path]:
    """Return the clean frames of one split, sorted so every run sees the same order."""
    tasks = SPLIT_TASKS[split]
    frames = [p for p in clean_dir.glob("*.png") if parse_frame_name(p.name)["task_id"] in tasks]
    return sorted(frames)


def fixed_labels() -> list[tuple[str, int]]:
    """Return every (kind, severity) the fixed val/test sets contain: none at 0, the rest at 1-5."""
    return [("none", 0)] + [(k, s) for k in CORRUPTED_KINDS for s in range(1, MAX_SEVERITY + 1)]


def sample_label(rng: np.random.Generator) -> tuple[str, int]:
    """Draw a training label: none with probability 0.2, otherwise a uniform kind and severity 1-5.

    Severity 0 only ever goes with none, because corrupt() at severity 0 returns the clean frame.
    """
    if rng.random() < NONE_PROBABILITY:
        return "none", 0
    return str(rng.choice(CORRUPTED_KINDS)), int(rng.integers(1, MAX_SEVERITY + 1))


def random_corrupted(frame: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str, int]:
    """Return (image, kind, severity) for one on-the-fly training sample.

    corrupt() gets a fresh child rng: motion_blur reads its angle from a copy of the rng it is
    given, so passing the same rng every time would give every training image the same angle.
    """
    kind, severity = sample_label(rng)
    child = np.random.default_rng(rng.integers(2**63))
    return corrupt(frame, kind, severity, child), kind, severity


def fixed_corrupted(
    frame: np.ndarray, frame_index: int, kind: str, severity: int, seed: int
) -> np.ndarray:
    """Return one fixed val/test image. The rng depends only on its inputs, so order doesn't matter."""
    rng = np.random.default_rng([seed, frame_index, KINDS.index(kind), severity])
    return corrupt(frame, kind, severity, rng)
