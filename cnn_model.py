"""Stage-2 CNN for CCTV motion event confirmation (PyTorch).

Default input (v2_diff_edges, 3 x 96 x 96):
    Channel 0 : amplified |curr - prev| fast difference
    Channel 1 : amplified |curr - ref|  slow difference
    Channel 2 : Sobel edge magnitude of current frame
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


DEFAULT_IMG_SIZE = 96
DEFAULT_FEATURE_MODE = "v2_diff_edges"


def build_cnn_input(
    curr_gray: np.ndarray,
    prev_gray: np.ndarray | None = None,
    ref_gray: np.ndarray | None = None,
    img_size: int = DEFAULT_IMG_SIZE,
    feature_mode: str = DEFAULT_FEATURE_MODE,
) -> np.ndarray:
    """Build a (3, H, W) float32 tensor in [0, 1] from grayscale frames.

    feature_mode:
      - 'v2_diff_edges' (default): [amplified fast_diff, amplified slow_diff, Sobel edge magnitude]
            Removes raw static background intensity so the CNN generalizes across unseen cameras.
      - 'v1_gray_diff' (legacy):   [curr_gray, fast_diff, slow_diff] / 255.0
    """
    if curr_gray.ndim == 3:
        curr_gray = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY)
    c = cv2.resize(curr_gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)

    if prev_gray is None:
        fast_diff = np.zeros_like(c)
    else:
        if prev_gray.ndim == 3:
            prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
        p = cv2.resize(prev_gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
        fast_diff = np.abs(c - p)

    if ref_gray is None:
        slow_diff = fast_diff.copy()
    else:
        if ref_gray.ndim == 3:
            ref_gray = cv2.cvtColor(ref_gray, cv2.COLOR_BGR2GRAY)
        r = cv2.resize(ref_gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
        slow_diff = np.abs(c - r)

    if feature_mode == "v1_gray_diff":
        stacked = np.stack([c, fast_diff, slow_diff], axis=0) / 255.0
        return stacked.astype(np.float32)

    # V2: amplify motion diffs (64 gray-levels saturates to 1.0) + Sobel edge magnitude
    ch_fast = np.clip(fast_diff / 64.0, 0.0, 1.0)
    ch_slow = np.clip(slow_diff / 64.0, 0.0, 1.0)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    ch_edge = np.clip(np.hypot(gx, gy) / 255.0, 0.0, 1.0)
    return np.stack([ch_fast, ch_slow, ch_edge], axis=0).astype(np.float32)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MotionConfirmCNN(nn.Module):
    """Compact binary classifier: predicts logit for `event` (1) vs `no_event` (0)."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 16, pool=True),
            ConvBlock(16, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 96, pool=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (B,)."""
        return self.classifier(self.features(x)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_checkpoint(
    path: str | Path,
    model: MotionConfirmCNN,
    img_size: int = DEFAULT_IMG_SIZE,
    threshold: float = 0.5,
    ref_gap: int = 40,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    metrics: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "in_channels": 3,
        "img_size": int(img_size),
        "threshold": float(threshold),
        "ref_gap": int(ref_gap),
        "feature_mode": str(feature_mode),
        "metrics": metrics or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[MotionConfirmCNN, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = MotionConfirmCNN(in_channels=int(ckpt.get("in_channels", 3)))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    meta = {
        "img_size": int(ckpt.get("img_size", DEFAULT_IMG_SIZE)),
        "threshold": float(ckpt.get("threshold", 0.5)),
        "ref_gap": int(ckpt.get("ref_gap", 40)),
        "feature_mode": str(ckpt.get("feature_mode", "v1_gray_diff")),
        "metrics": ckpt.get("metrics", {}),
    }
    return model, meta


class CNNStage2Predictor:
    """Drop-in inference helper used by pipeline.py Stage2."""

    def __init__(self, model_path: str | Path, threshold: float | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load_checkpoint(model_path, self.device)
        self.img_size = self.meta["img_size"]
        self.feature_mode = self.meta["feature_mode"]
        self.threshold = self.meta["threshold"] if threshold is None else float(threshold)

    @torch.no_grad()
    def predict_proba(
        self,
        curr_gray: np.ndarray,
        prev_gray: np.ndarray | None = None,
        ref_gray: np.ndarray | None = None,
    ) -> float:
        arr = build_cnn_input(curr_gray, prev_gray, ref_gray, img_size=self.img_size, feature_mode=self.feature_mode)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        logit = self.model(x)
        return float(torch.sigmoid(logit).item())

    def confirm(
        self,
        curr_gray: np.ndarray,
        prev_gray: np.ndarray | None = None,
        ref_gray: np.ndarray | None = None,
    ) -> tuple[bool, str]:
        prob = self.predict_proba(curr_gray, prev_gray, ref_gray)
        return prob >= self.threshold, f"cnn(p={prob:.2f})"
