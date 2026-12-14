"""Unit tests for MotionConfirmCNN, CDnet auto-labeling, and strict video-wise splitting.

Run: python tests/test_cnn.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from cnn_model import (
    CNNStage2Predictor,
    MotionConfirmCNN,
    build_cnn_input,
    load_checkpoint,
    save_checkpoint,
)
from dataset_cdnet import label_from_cdnet_mask, video_wise_split


def test_model_and_checkpoint():
    model = MotionConfirmCNN(in_channels=3)
    n_params = model.count_parameters()
    assert 50_000 < n_params < 150_000, f"unexpected param count: {n_params}"

    x = torch.randn(4, 3, 96, 96)
    logits = model(x)
    assert logits.shape == (4,), f"expected (4,), got {logits.shape}"

    # Verify backward gradient flow
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)

    # Verify checkpoint roundtrip + predictor helper
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = pathlib.Path(tmp) / "test_cnn.pt"
        save_checkpoint(ckpt_path, model, img_size=96, threshold=0.45, ref_gap=40)
        loaded, meta = load_checkpoint(ckpt_path)
        assert meta["img_size"] == 96 and abs(meta["threshold"] - 0.45) < 1e-6

        model.eval()
        with torch.no_grad():
            diff = float((model(x) - loaded(x)).abs().max().item())
        assert diff < 1e-5, f"checkpoint mismatch: {diff}"

        pred = CNNStage2Predictor(ckpt_path)
        g1 = np.zeros((120, 160), dtype=np.uint8)
        g2 = np.full((120, 160), 200, dtype=np.uint8)
        ok, tag = pred.confirm(g2, g1, g1)
        assert isinstance(ok, bool) and tag.startswith("cnn(p=")

    print(f"PASS  MotionConfirmCNN ({n_params:,} params, forward/backward/checkpoint)")


def test_build_cnn_input():
    g = np.full((120, 160), 100, dtype=np.uint8)
    arr = build_cnn_input(g, None, None, img_size=96)
    assert arr.shape == (3, 96, 96) and arr.dtype == np.float32
    # V2 channels: [fast_diff, slow_diff, sobel_edges] -> all zeros for flat frame with no prev
    assert np.allclose(arr[0], 0.0) and np.allclose(arr[1], 0.0) and np.allclose(arr[2], 0.0)
    # Check amplified motion diff & Sobel edge on bright moving box
    g2 = g.copy()
    g2[30:70, 40:90] = 200
    arr2 = build_cnn_input(g2, g, g, img_size=96)
    assert float(arr2[0].max()) > 0.9 and float(arr2[2].max()) > 0.1
    print("PASS  build_cnn_input (V2 motion+edge channels, shape, dtype)")


def test_cdnet_mask_labeling():
    # Static background only -> 0
    bg = np.zeros((64, 64), dtype=np.uint8)
    assert label_from_cdnet_mask(bg) == (0, 0)

    # Hard shadow (50) + unknown boundary (170) without fg (255) -> 0 (NOT an event!)
    shadow = np.zeros((64, 64), dtype=np.uint8)
    shadow[10:30, 10:30] = 50
    shadow[30:35, 10:30] = 170
    assert label_from_cdnet_mask(shadow) == (0, 0)

    # Entire frame outside ROI (85) -> None (skip)
    outside = np.full((64, 64), 85, dtype=np.uint8)
    assert label_from_cdnet_mask(outside) == (None, 0)

    # True foreground (255) >= min_fg_pixels -> 1
    fg = np.zeros((64, 64), dtype=np.uint8)
    fg[20:30, 20:30] = 255  # 100 pixels
    assert label_from_cdnet_mask(fg, min_fg_pixels=20) == (1, 100)

    # Ambiguous tiny speck (5 pixels < 20) -> None
    tiny = np.zeros((64, 64), dtype=np.uint8)
    tiny[0, :5] = 255
    assert label_from_cdnet_mask(tiny, min_fg_pixels=20) == (None, 5)
    print("PASS  CDnet mask auto-labeling (fg=255 vs shadow=50 vs outsideROI=85)")


def test_video_wise_split_no_leakage():
    vids = [
        "baseline/highway", "baseline/office", "baseline/pedestrians", "baseline/PETS2006",
        "dynamicBackground/boats", "dynamicBackground/canoe", "dynamicBackground/fountain01", "dynamicBackground/overpass",
        "nightVideos/bridgeEntry", "nightVideos/busyBoulvard", "nightVideos/fluidHighway", "nightVideos/streetCornerAtNight",
        "shadow/backdoor", "shadow/bungalows", "shadow/busStation", "shadow/copyMachine",
    ]
    splits = video_wise_split(vids, val_ratio=0.15, test_ratio=0.25, seed=42)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert (tr & va) == set() and (tr & te) == set() and (va & te) == set()
    assert (tr | va | te) == set(vids)
    print(f"PASS  video_wise_split (train={len(tr)}, val={len(va)}, test={len(te)}, 0 overlap)")


if __name__ == "__main__":
    test_model_and_checkpoint()
    test_build_cnn_input()
    test_cdnet_mask_labeling()
    test_video_wise_split_no_leakage()
    print("\nALL CNN & CDNET TESTS PASSED")
