"""Tests for the detector model, preprocessing and the app contract (F2).

They use an untrained model, so no weights are downloaded and nothing depends on training.
"""

import numpy as np
import pytest
import torch

from src.corruptions import KINDS
from src.detector import (
    INPUT_SIZE,
    Detector,
    decide,
    load_detector,
    predict,
    preprocess,
    save_detector,
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Detector(pretrained=False).eval()


def test_forward_shapes(model):
    kind, severity = model(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE))
    assert kind.shape == (2, 5) and severity.shape == (2, 6)


@pytest.mark.parametrize("shape", [(256, 256, 3), (480, 640, 3), (100, 37, 3)])
def test_preprocess_any_size(shape):
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    tensor = preprocess(image)
    assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE) and tensor.dtype == torch.float32


@pytest.mark.parametrize("bad", [np.zeros((64, 64), np.uint8), np.zeros((64, 64, 4), np.uint8),
                                 np.zeros((64, 64, 3), np.float32)])
def test_preprocess_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        preprocess(bad)


def test_decide_follows_label_rule():
    kind_logits = torch.tensor([[9.0, 0, 0, 0, 0], [0, 9.0, 0, 0, 0], [0, 0, 9.0, 0, 0]])
    severity_logits = torch.tensor([[0, 9.0, 0, 0, 0, 0], [9.0, 0, 0, 1.0, 0, 0], [0, 0, 0, 0, 0, 9.0]])
    kind, severity = decide(kind_logits, severity_logits)
    assert kind.tolist() == [0, 1, 2]
    # none forces 0; a corruption never gets 0, so the best of 1-5 wins.
    assert severity.tolist() == [0, 3, 5]


def test_predict_contract(model):
    image = np.random.default_rng(1).integers(0, 256, (300, 200, 3), dtype=np.uint8)
    out = predict(model, image)
    assert set(out) == {"kind", "kind_probs", "severity", "severity_probs"}
    assert out["kind"] in KINDS and set(out["kind_probs"]) == set(KINDS)
    assert abs(sum(out["kind_probs"].values()) - 1) < 1e-5
    assert len(out["severity_probs"]) == 6 and abs(sum(out["severity_probs"]) - 1) < 1e-5
    assert isinstance(out["severity"], int)
    assert (out["severity"] == 0) == (out["kind"] == "none")


def test_save_load_round_trip(model, tmp_path):
    path = tmp_path / "detector.pt"
    save_detector(model, str(path), epoch=3)
    loaded = load_detector(str(path))
    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        for a, b in zip(model(x), loaded(x)):
            assert torch.allclose(a, b)
    assert not loaded.training
