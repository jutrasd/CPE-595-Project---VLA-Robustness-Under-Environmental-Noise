"""Tests for the detector's splits, labels and corrupted samples (F1)."""

from collections import Counter

import numpy as np
import pytest

from src.corruptions import corrupt
from src.detector_data import (
    SPLIT_TASKS,
    fixed_corrupted,
    fixed_labels,
    frame_name,
    parse_frame_name,
    random_corrupted,
    sample_label,
    split_of,
)


@pytest.fixture
def frame():
    """A textured frame, so blur and noise change it visibly."""
    return np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)


def test_splits_cover_each_task_once():
    tasks = [t for split in SPLIT_TASKS.values() for t in split]
    assert sorted(tasks) == list(range(10))
    assert split_of(7) == "val" and split_of(8) == "test" and split_of(0) == "train"


def test_frame_name_round_trips():
    name = frame_name(7, 1, 42, "wrist")
    assert name == "task07_init1_step042_wrist.png"
    assert parse_frame_name(name) == {"task_id": 7, "init_state": 1, "step": 42, "camera": "wrist"}
    with pytest.raises(ValueError):
        parse_frame_name("task07_step042.png")


def test_fixed_labels_are_21_unique_pairs():
    labels = fixed_labels()
    assert len(labels) == len(set(labels)) == 21
    assert ("none", 0) in labels
    assert all(s >= 1 for k, s in labels if k != "none")


def test_sample_label_distribution():
    rng = np.random.default_rng(1)
    labels = [sample_label(rng) for _ in range(20000)]
    assert all(s == 0 for k, s in labels if k == "none")
    assert all(1 <= s <= 5 for k, s in labels if k != "none")
    kinds = Counter(k for k, _ in labels)
    assert abs(kinds["none"] / len(labels) - 0.2) < 0.02
    assert len(kinds) == 5


def test_random_corrupted_matches_its_label(frame):
    rng = np.random.default_rng(2)
    for _ in range(50):
        image, kind, severity = random_corrupted(frame, rng)
        assert image.shape == frame.shape and image.dtype == np.uint8
        assert np.array_equal(image, frame) == (kind == "none")


def test_random_motion_blur_angle_varies(frame):
    # Motion blur reads its angle from a copy of the rng, so a shared rng would repeat it.
    # Nearby angles can round to the same pixel kernel, so only require that most differ.
    rng = np.random.default_rng(3)
    images = []
    while len(images) < 10:
        image, kind, severity = random_corrupted(frame, rng)
        if kind == "motion_blur" and severity == 5:
            images.append(image)
    assert len({im.tobytes() for im in images}) >= 6


def test_fixed_corrupted_is_reproducible(frame):
    a = fixed_corrupted(frame, 3, "low_light", 4, seed=595)
    b = fixed_corrupted(frame, 3, "low_light", 4, seed=595)
    c = fixed_corrupted(frame, 4, "low_light", 4, seed=595)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.array_equal(fixed_corrupted(frame, 3, "none", 0, seed=595), frame)


def test_fixed_corrupted_uses_the_contract(frame):
    rng = np.random.default_rng([595, 0, 2, 3])
    assert np.array_equal(fixed_corrupted(frame, 0, "defocus_blur", 3, seed=595),
                          corrupt(frame, "defocus_blur", 3, rng))
