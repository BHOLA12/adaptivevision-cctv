"""CDnet 2014 dataset loader with mask-based labeling and video-wise splits.

Ground-truth pixel values in CDnet 2014:
    0   = static background
    50  = hard shadow (not counted as motion)
    85  = outside ROI (ignored)
    170 = unknown motion
    255 = moving foreground (event if count >= min_fg_pixels)

Splits are performed video-wise so frames from the same video never appear in multiple splits.
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cnn_model import DEFAULT_IMG_SIZE, build_cnn_input
import make_demo_video as demo_gen


# CDnet 2014 pixel values
CDNET_FG = 255
CDNET_OUTSIDE_ROI = 85


@dataclass
class FrameSample:
    video_id: str          # "<category>/<video>"
    category: str
    frame_idx: int
    curr_path: str
    prev_path: str
    ref_path: str
    label: int             # 1 = event, 0 = no_event
    fg_pixels: int


def label_from_cdnet_mask(mask: np.ndarray, min_fg_pixels: int = 20) -> tuple[int | None, int]:
    """Derive binary event label from a CDnet ground-truth mask.

    Returns:
        (label, fg_pixels) where label is:
            1    if fg_pixels >= min_fg_pixels
            0    if fg_pixels == 0 and valid ROI pixels exist
            None if the entire frame is outside ROI (all 85) or ambiguous tiny noise
    """
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    # Frames entirely marked outside ROI (85) have no valid ground truth
    if np.all(mask == CDNET_OUTSIDE_ROI):
        return None, 0
    fg_pixels = int(np.count_nonzero(mask == CDNET_FG))
    if fg_pixels >= min_fg_pixels:
        return 1, fg_pixels
    if fg_pixels == 0:
        return 0, 0
    # Between 1 and min_fg_pixels - 1: ambiguous tiny speck -> skip during training
    return None, fg_pixels


def _read_temporal_roi(video_dir: Path) -> tuple[int, int] | None:
    roi_file = video_dir / "temporalROI.txt"
    if not roi_file.exists():
        return None
    parts = roi_file.read_text(encoding="utf-8", errors="ignore").strip().split()
    if len(parts) >= 2:
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return None
    return None


def discover_cdnet_videos(cdnet_root: str | Path, categories: list[str] | None = None) -> list[tuple[str, str, Path]]:
    """Find all (category, video_name, video_dir) folders containing input/ and groundtruth/.

    Uses recursive discovery so any zip nesting (e.g., dataset/, dataset2014/dataset/, or flat)
    works automatically.
    """
    root = Path(cdnet_root)
    if not root.exists():
        raise FileNotFoundError(f"CDnet root not found: {root}")

    cat_filter = {c.lower() for c in categories} if categories else None
    seen: set[Path] = set()
    found: list[tuple[str, str, Path]] = []
    for input_dir in sorted(root.rglob("input")):
        if not input_dir.is_dir():
            continue
        vid_dir = input_dir.parent
        if vid_dir in seen or not (vid_dir / "groundtruth").is_dir():
            continue
        seen.add(vid_dir)
        cat_name = vid_dir.parent.name
        if cat_filter and cat_name.lower() not in cat_filter:
            continue
        found.append((cat_name, vid_dir.name, vid_dir))
    return found


def index_cdnet_video(
    category: str,
    video_name: str,
    video_dir: Path,
    ref_gap: int = 40,
    stride: int = 2,
    min_fg_pixels: int = 20,
    max_frames_per_video: int | None = None,
) -> list[FrameSample]:
    """Auto-label all valid frames of one CDnet video."""
    input_files = sorted((video_dir / "input").glob("in*.*"))
    gt_dir = video_dir / "groundtruth"
    if not input_files:
        return []

    roi = _read_temporal_roi(video_dir)
    video_id = f"{category}/{video_name}"
    samples: list[FrameSample] = []

    for i in range(1, len(input_files), max(1, stride)):
        frame_num = i + 1  # CDnet files are 1-based: in000001.jpg
        if roi is not None and not (roi[0] <= frame_num <= roi[1]):
            continue

        in_path = input_files[i]
        stem_digits = "".join(ch for ch in in_path.stem if ch.isdigit())
        gt_path = None
        for ext in (".png", ".bmp", ".jpg"):
            cand = gt_dir / f"gt{stem_digits}{ext}"
            if cand.exists():
                gt_path = cand
                break
        if gt_path is None:
            continue

        mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        label, fg_pixels = label_from_cdnet_mask(mask, min_fg_pixels=min_fg_pixels)
        if label is None:
            continue

        prev_path = input_files[max(0, i - 1)]
        ref_path = input_files[max(0, i - ref_gap)]
        samples.append(
            FrameSample(
                video_id=video_id,
                category=category,
                frame_idx=frame_num,
                curr_path=str(in_path),
                prev_path=str(prev_path),
                ref_path=str(ref_path),
                label=label,
                fg_pixels=fg_pixels,
            )
        )
        if max_frames_per_video and len(samples) >= max_frames_per_video:
            break
    return samples


def video_wise_split(
    video_ids: list[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, set[str]]:
    """Split video IDs strictly by video (stratified per category when possible).

    Guarantees ZERO video overlap across train, val, and test splits.
    """
    unique_vids = sorted(set(video_ids))
    if len(unique_vids) < 3:
        raise ValueError(f"Need at least 3 videos for train/val/test split, got {len(unique_vids)}")

    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {}
    for vid in unique_vids:
        cat = vid.split("/", 1)[0] if "/" in vid else "default"
        by_cat.setdefault(cat, []).append(vid)

    train_vids, val_vids, test_vids = set(), set(), set()
    small_pool: list[str] = []

    for cat in sorted(by_cat):
        vids = by_cat[cat][:]
        rng.shuffle(vids)
        if len(vids) < 3:
            small_pool.extend(vids)
            continue
        n_test = max(1, int(round(len(vids) * test_ratio)))
        n_val = max(1, int(round(len(vids) * val_ratio)))
        if n_test + n_val >= len(vids):
            n_test = 1
            n_val = 1
        test_vids.update(vids[:n_test])
        val_vids.update(vids[n_test : n_test + n_val])
        train_vids.update(vids[n_test + n_val :])

    if small_pool:
        rng.shuffle(small_pool)
        n = len(small_pool)
        n_test = max(1 if not test_vids else 0, int(round(n * test_ratio)))
        n_val = max(1 if not val_vids else 0, int(round(n * val_ratio)))
        while n_test + n_val >= n and (n_test > 0 or n_val > 0):
            if n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
        test_vids.update(small_pool[:n_test])
        val_vids.update(small_pool[n_test : n_test + n_val])
        train_vids.update(small_pool[n_test + n_val :])

    # Final safety guarantees
    assert not (train_vids & val_vids)
    assert not (train_vids & test_vids)
    assert not (val_vids & test_vids)
    return {"train": train_vids, "val": val_vids, "test": test_vids}


def save_manifest_csv(samples: list[FrameSample], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "category", "frame_idx", "curr_path", "prev_path", "ref_path", "label", "fg_pixels"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in samples:
            w.writerow(s.__dict__)
    return path


def load_manifest_csv(path: str | Path) -> list[FrameSample]:
    samples: list[FrameSample] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append(
                FrameSample(
                    video_id=row["video_id"],
                    category=row["category"],
                    frame_idx=int(row["frame_idx"]),
                    curr_path=row["curr_path"],
                    prev_path=row["prev_path"],
                    ref_path=row["ref_path"],
                    label=int(row["label"]),
                    fg_pixels=int(row["fg_pixels"]),
                )
            )
    return samples


def _augment_tensor(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Consistent augmentation across all 3 motion+edge channels."""
    out = arr.copy()
    # Horizontal flip
    if rng.random() < 0.5:
        out = out[:, :, ::-1].copy()
    # Vertical flip (motion blobs & edges are orientation-agnostic in top-down/tilted CCTV)
    if rng.random() < 0.25:
        out = out[:, ::-1, :].copy()
    # Mild gain scaling across channels (simulates lighting / contrast variation)
    if rng.random() < 0.5:
        scale = float(rng.uniform(0.8, 1.25))
        out = np.clip(out * scale, 0.0, 1.0)
    # Mild sensor noise
    if rng.random() < 0.4:
        noise = rng.normal(0.0, 0.02, size=out.shape).astype(np.float32)
        out = np.clip(out + noise, 0.0, 1.0)
    return out


class CDnetMotionDataset(Dataset):
    """PyTorch Dataset reading auto-labeled CDnet 2014 frame triples."""

    def __init__(
        self,
        samples: list[FrameSample],
        img_size: int = DEFAULT_IMG_SIZE,
        augment: bool = False,
        seed: int = 42,
    ):
        self.samples = samples
        self.img_size = img_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        curr = cv2.imread(s.curr_path, cv2.IMREAD_GRAYSCALE)
        prev = cv2.imread(s.prev_path, cv2.IMREAD_GRAYSCALE)
        ref = cv2.imread(s.ref_path, cv2.IMREAD_GRAYSCALE)
        if curr is None:
            raise FileNotFoundError(f"Could not read frame: {s.curr_path}")
        arr = build_cnn_input(curr, prev, ref, img_size=self.img_size)
        if self.augment:
            arr = _augment_tensor(arr, self.rng)
        return torch.from_numpy(arr), torch.tensor(float(s.label), dtype=torch.float32)


class SyntheticMotionDataset(Dataset):
    """In-memory synthetic CCTV dataset (multiple distinct videos, video-wise split).

    Useful to verify end-to-end CNN training & pipeline integration immediately,
    even before downloading CDnet 2014.
    """

    def __init__(
        self,
        clips: list[tuple[list[np.ndarray], list[int]]],
        ref_gap: int = 40,
        stride: int = 2,
        img_size: int = DEFAULT_IMG_SIZE,
        augment: bool = False,
        seed: int = 42,
    ):
        self.img_size = img_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.items: list[tuple[np.ndarray, int]] = []

        for frames, labels in clips:
            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
            for i in range(1, len(grays), max(1, stride)):
                arr = build_cnn_input(
                    grays[i],
                    grays[i - 1],
                    grays[max(0, i - ref_gap)],
                    img_size=img_size,
                )
                self.items.append((arr, int(labels[i])))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        arr, label = self.items[idx]
        if self.augment:
            arr = _augment_tensor(arr, self.rng)
        return torch.from_numpy(arr), torch.tensor(float(label), dtype=torch.float32)


def build_synthetic_splits(
    n_videos: int = 8,
    frames_per_video: int = 360,
    ref_gap: int = 40,
    stride: int = 2,
    img_size: int = DEFAULT_IMG_SIZE,
    seed: int = 42,
) -> tuple[SyntheticMotionDataset, SyntheticMotionDataset, SyntheticMotionDataset]:
    """Generate `n_videos` distinct synthetic CCTV clips and split them video-wise."""
    rng = random.Random(seed)
    video_ids = [f"synthetic/clip_{i:02d}" for i in range(n_videos)]
    splits = video_wise_split(video_ids, val_ratio=0.15, test_ratio=0.25, seed=seed)

    grouped: dict[str, list[tuple[list[np.ndarray], list[int]]]] = {"train": [], "val": [], "test": []}
    for i, vid in enumerate(video_ids):
        events = [
            dict(kind="fast", start=60 + (i * 7) % 40, end=125 + (i * 7) % 40),
            dict(kind="slow", start=190 + (i * 11) % 30, end=295 + (i * 11) % 30, x0=180 + (i * 15) % 80),
        ]
        # Mix daytime, nighttime, swaying tree, and calm scenes
        frames, labels = demo_gen.render_clip(
            frames_per_video,
            seed=seed + i * 17,
            events=events,
            tree=(i % 3 != 0),
            night=(i % 4 == 3),
        )
        for split_name, vid_set in splits.items():
            if vid in vid_set:
                grouped[split_name].append((frames, labels))
                break

    train_ds = SyntheticMotionDataset(grouped["train"], ref_gap=ref_gap, stride=stride, img_size=img_size, augment=True, seed=seed)
    val_ds = SyntheticMotionDataset(grouped["val"], ref_gap=ref_gap, stride=stride, img_size=img_size, augment=False, seed=seed + 1)
    test_ds = SyntheticMotionDataset(grouped["test"], ref_gap=ref_gap, stride=stride, img_size=img_size, augment=False, seed=seed + 2)
    return train_ds, val_ds, test_ds


def prepare_cdnet_splits(
    cdnet_root: str | Path,
    out_dir: str | Path | None = None,
    categories: list[str] | None = None,
    ref_gap: int = 40,
    stride: int = 2,
    min_fg_pixels: int = 20,
    max_frames_per_video: int | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, list[FrameSample]]:
    videos = discover_cdnet_videos(cdnet_root, categories=categories)
    if not videos:
        raise RuntimeError(f"No CDnet videos found under {cdnet_root}")

    all_samples: list[FrameSample] = []
    for cat, vname, vdir in videos:
        all_samples.extend(
            index_cdnet_video(
                cat,
                vname,
                vdir,
                ref_gap=ref_gap,
                stride=stride,
                min_fg_pixels=min_fg_pixels,
                max_frames_per_video=max_frames_per_video,
            )
        )

    splits = video_wise_split([s.video_id for s in all_samples], val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    by_split = {
        name: [s for s in all_samples if s.video_id in vids]
        for name, vids in splits.items()
    }
    if out_dir is not None:
        out_path = Path(out_dir)
        for name, items in by_split.items():
            save_manifest_csv(items, out_path / f"{name}.csv")
    return by_split


def main():
    ap = argparse.ArgumentParser(description="Auto-label CDnet 2014 and create video-wise train/val/test CSVs.")
    ap.add_argument("--cdnet", required=True, help="Path to CDnet 2014 root directory")
    ap.add_argument("--out", default="data_splits", help="Output folder for train.csv, val.csv, test.csv")
    ap.add_argument("--categories", nargs="*", default=None, help="Optional category filter (e.g. baseline dynamicBackground nightVideos)")
    ap.add_argument("--ref-gap", type=int, default=40, help="Frame gap for slow-motion reference channel")
    ap.add_argument("--stride", type=int, default=2, help="Sample every Nth frame")
    ap.add_argument("--min-fg-pixels", type=int, default=20, help="Minimum GT==255 pixels to mark frame as event")
    ap.add_argument("--max-per-video", type=int, default=None, help="Optional cap on frames per video")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_split = prepare_cdnet_splits(
        args.cdnet,
        out_dir=args.out,
        categories=args.categories,
        ref_gap=args.ref_gap,
        stride=args.stride,
        min_fg_pixels=args.min_fg_pixels,
        max_frames_per_video=args.max_per_video,
        seed=args.seed,
    )
    for name, items in by_split.items():
        n_pos = sum(s.label for s in items)
        n_vids = len({s.video_id for s in items})
        print(f"{name:5s} : {len(items):6d} frames | {n_pos:6d} events ({100*n_pos/max(1,len(items)):5.1f}%) | {n_vids:2d} videos")


if __name__ == "__main__":
    main()
