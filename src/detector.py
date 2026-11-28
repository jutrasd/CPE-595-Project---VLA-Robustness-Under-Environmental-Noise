"""Degradation detector: ResNet-18 with a corruption-kind head and a severity head (F2).

The app codes against load_detector() and predict(); see docs/FINAL_PLAN.md. preprocess() is
shared by training, evaluation and the app, so all three feed the model identically.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.corruptions import KINDS, MAX_SEVERITY
from src.detector_data import random_corrupted

INPUT_SIZE = 224
N_SEVERITIES = MAX_SEVERITY + 1
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Detector(nn.Module):
    """ResNet-18 backbone with two linear heads: kind (5 classes) and severity (6 classes)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.kind_head = nn.Linear(features, len(KINDS))
        self.severity_head = nn.Linear(features, N_SEVERITIES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (kind logits, severity logits) for a batch of preprocessed images."""
        features = self.backbone(x)
        return self.kind_head(features), self.severity_head(features)


def preprocess(image: np.ndarray) -> torch.Tensor:
    """Turn an HxWx3 uint8 RGB image of any size into a normalized 3x224x224 float tensor.

    Training images are corrupted at 256x256 and then resized here, so an upload is resized the
    same way. Non-square images are squashed rather than cropped, so no edge content is lost.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected an HxWx3 uint8 RGB image, got {image.shape} {image.dtype}.")
    # INTER_AREA averages when shrinking, so it doesn't alias fine texture into fake sharpness.
    resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    normalized = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy())


def read_rgb(path) -> np.ndarray:
    """Read an image file as HxWx3 uint8 RGB."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class TrainSet(torch.utils.data.Dataset):
    """Clean frames corrupted on the fly, so every epoch sees new corruptions.

    Each frame appears `repeats` times per epoch. The rng is created inside each DataLoader
    worker from torch.initial_seed(), which differs per worker and per epoch but follows from
    the loader's seed, so runs are reproducible without workers sharing one random stream.
    """

    def __init__(self, frame_paths, repeats: int = 1):
        self.frames = [read_rgb(p) for p in frame_paths]
        self.repeats = repeats
        self.rng = None

    def __len__(self) -> int:
        return len(self.frames) * self.repeats

    def __getitem__(self, index: int):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed())
        image, kind, severity = random_corrupted(self.frames[index % len(self.frames)], self.rng)
        return preprocess(image), KINDS.index(kind), severity


class FixedSet(torch.utils.data.Dataset):
    """A precomputed val or test set: rows of data/detector/<split>/labels.csv."""

    def __init__(self, split_dir):
        self.root = Path(split_dir)
        self.labels = pd.read_csv(self.root / "labels.csv")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        row = self.labels.iloc[index]
        image = read_rgb(self.root / row["path"])
        return preprocess(image), KINDS.index(row["kind"]), int(row["severity"])


def save_detector(model: Detector, path: str, **info) -> None:
    """Save the weights plus a small info dict (epoch, validation loss, ...) for traceability."""
    torch.save({"state_dict": model.state_dict(), "kinds": list(KINDS), "info": info}, path)


def load_detector(path: str = "models/detector.pt") -> "torch.nn.Module":
    """Load the trained detector on CPU, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["kinds"] != list(KINDS):
        raise ValueError(f"{path} was trained on kinds {checkpoint['kinds']}, not {list(KINDS)}.")
    model = Detector(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def decide(kind_logits: torch.Tensor, severity_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (kind index, severity) per row, applying the label rule the training data follows.

    The heads are independent, so they can disagree. none always means severity 0, and a
    corruption always has severity 1-5, so the severity argmax is taken over the allowed range.
    Evaluation uses this too, so reported metrics match what the app shows.
    """
    kind = kind_logits.argmax(dim=1)
    severity = severity_logits[:, 1:].argmax(dim=1) + 1
    return kind, torch.where(kind == KINDS.index("none"), torch.zeros_like(severity), severity)


def predict(model, image: np.ndarray) -> dict:
    """image: HxWx3 uint8 RGB, any size. Returns
    {"kind": str, "kind_probs": {kind: float}, "severity": int, "severity_probs": [float]*6}.
    Runs on CPU."""
    model = model.cpu().eval()
    with torch.no_grad():
        kind_logits, severity_logits = model(preprocess(image)[None])
    kind, severity = decide(kind_logits, severity_logits)
    return {
        "kind": KINDS[int(kind[0])],
        "kind_probs": dict(zip(KINDS, torch.softmax(kind_logits[0], dim=0).tolist())),
        "severity": int(severity[0]),
        "severity_probs": torch.softmax(severity_logits[0], dim=0).tolist(),
    }
