"""
train_cnn.py  --  Train & evaluate MotionConfirmCNN (Stage-2 CCTV motion classifier)

Supports:
    1. CDnet 2014 directly (auto-labels + video-wise split):
       python train_cnn.py --cdnet path/to/CDnet2014 --epochs 15 --out models/motion_cnn.pt

    2. Pre-generated split CSVs (from dataset_cdnet.py):
       python train_cnn.py --splits data_splits --epochs 15 --out models/motion_cnn.pt

    3. Synthetic multi-video CCTV clips (quick verification before downloading CDnet):
       python train_cnn.py --synthetic --epochs 8 --out models/motion_cnn.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cnn_model import DEFAULT_FEATURE_MODE, DEFAULT_IMG_SIZE, MotionConfirmCNN, save_checkpoint
from dataset_cdnet import (
    CDnetMotionDataset,
    build_synthetic_splits,
    load_manifest_csv,
    prepare_cdnet_splits,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    y = targets.astype(np.int64)
    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    bal_acc = 0.5 * (rec + spec)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(acc, 4),
        "balanced_acc": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    all_probs, all_targets = [], []
    total_loss, n_items = 0.0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        n_items += x.size(0)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(y.cpu().numpy())
    probs = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)
    targets = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
    return probs, targets, total_loss / max(1, n_items)


def find_best_threshold(probs: np.ndarray, targets: np.ndarray) -> tuple[float, dict]:
    """Select threshold maximizing 0.5*F1 + 0.5*BalancedAccuracy to avoid all-positive collapse."""
    best_thr, best_m = 0.5, compute_metrics(probs, targets, 0.5)
    best_score = 0.5 * best_m["f1"] + 0.5 * best_m["balanced_acc"]
    for thr in np.linspace(0.30, 0.75, 19):
        m = compute_metrics(probs, targets, float(thr))
        score = 0.5 * m["f1"] + 0.5 * m["balanced_acc"]
        if score > best_score:
            best_score = score
            best_thr, best_m = float(thr), m
    return best_thr, best_m


def _count_labels(ds) -> tuple[int, int]:
    if hasattr(ds, "samples"):
        pos = sum(int(s.label) for s in ds.samples)
    elif hasattr(ds, "items"):
        pos = sum(int(lbl) for _, lbl in ds.items)
    else:
        pos = sum(int(ds[i][1].item()) for i in range(len(ds)))
    return pos, len(ds) - pos


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[train_cnn] device={device}  img_size={args.img_size}  epochs={args.epochs}  batch={args.batch_size}")

    # ---- Build datasets (strict video-wise split)
    if args.synthetic:
        print("[data] generating synthetic multi-video CCTV dataset (video-wise split)...")
        train_ds, val_ds, test_ds = build_synthetic_splits(
            n_videos=args.synth_videos,
            frames_per_video=args.synth_frames,
            ref_gap=args.ref_gap,
            stride=args.stride,
            img_size=args.img_size,
            seed=args.seed,
        )
    elif args.splits:
        sp = Path(args.splits)
        print(f"[data] loading manifests from {sp}")
        train_ds = CDnetMotionDataset(load_manifest_csv(sp / "train.csv"), img_size=args.img_size, augment=True, seed=args.seed)
        val_ds = CDnetMotionDataset(load_manifest_csv(sp / "val.csv"), img_size=args.img_size, augment=False, seed=args.seed + 1)
        test_ds = CDnetMotionDataset(load_manifest_csv(sp / "test.csv"), img_size=args.img_size, augment=False, seed=args.seed + 2)
    elif args.cdnet:
        print(f"[data] indexing CDnet 2014 at {args.cdnet} (video-wise split)...")
        by_split = prepare_cdnet_splits(
            args.cdnet,
            out_dir=args.save_splits,
            categories=args.categories,
            ref_gap=args.ref_gap,
            stride=args.stride,
            min_fg_pixels=args.min_fg_pixels,
            max_frames_per_video=args.max_per_video,
            seed=args.seed,
        )
        train_ds = CDnetMotionDataset(by_split["train"], img_size=args.img_size, augment=True, seed=args.seed)
        val_ds = CDnetMotionDataset(by_split["val"], img_size=args.img_size, augment=False, seed=args.seed + 1)
        test_ds = CDnetMotionDataset(by_split["test"], img_size=args.img_size, augment=False, seed=args.seed + 2)
    else:
        raise SystemExit("Provide one of: --cdnet <dir>, --splits <dir>, or --synthetic")

    n_pos, n_neg = _count_labels(train_ds)
    print(f"[data] train={len(train_ds)} (pos={n_pos}, neg={n_neg}) | val={len(val_ds)} | test={len(test_ds)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    # ---- Model, class-weighted loss, optimizer
    model = MotionConfirmCNN(in_channels=3, dropout=args.dropout).to(device)
    print(f"[model] MotionConfirmCNN parameters: {model.count_parameters():,}")

    pos_weight_val = float(np.clip(n_neg / max(1, n_pos), 0.25, 10.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_score = -1.0
    best_epoch = 0
    best_state = None
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            # Mild label smoothing (0.05) reduces overconfidence on unseen cameras
            y_smooth = y * 0.95 + 0.025
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y_smooth)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
        scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_probs, val_targets, val_loss = collect_predictions(model, val_loader, device)
        val_m = compute_metrics(val_probs, val_targets, threshold=0.5)
        val_score = 0.5 * val_m["f1"] + 0.5 * val_m["balanced_acc"]
        history.append(dict(
            epoch=epoch,
            train_loss=round(train_loss, 4),
            val_loss=round(val_loss, 4),
            val_f1=val_m["f1"],
            val_acc=val_m["accuracy"],
            val_bal_acc=val_m["balanced_acc"],
        ))
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_m['accuracy']:.3f}  val_bal={val_m['balanced_acc']:.3f}  "
            f"val_prec={val_m['precision']:.3f}  val_rec={val_m['recall']:.3f}  val_f1={val_m['f1']:.3f}"
        )
        if val_score >= best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[model] Restored best checkpoint from Epoch {best_epoch:02d} (val_score={best_val_score:.4f})")

    # Tune decision threshold on validation split, then evaluate once on held-out test videos
    val_probs, val_targets, _ = collect_predictions(model, val_loader, device)
    best_thr, val_tuned = find_best_threshold(val_probs, val_targets)
    test_probs, test_targets, test_loss = collect_predictions(model, test_loader, device)
    test_m = compute_metrics(test_probs, test_targets, threshold=best_thr)

    # Optional per-category breakdown when evaluating CDnet manifests
    per_category = {}
    if hasattr(test_ds, "samples") and len(test_ds.samples) == len(test_probs):
        cats = sorted({s.category for s in test_ds.samples})
        for cat in cats:
            idx_c = np.array([i for i, s in enumerate(test_ds.samples) if s.category == cat], dtype=np.int64)
            per_category[cat] = compute_metrics(test_probs[idx_c], test_targets[idx_c], threshold=best_thr)

    elapsed = round(time.time() - t0, 1)
    summary = {
        "source": "synthetic" if args.synthetic else (args.splits or args.cdnet),
        "feature_mode": DEFAULT_FEATURE_MODE,
        "params": model.count_parameters(),
        "img_size": args.img_size,
        "ref_gap": args.ref_gap,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "train_time_sec": elapsed,
        "best_threshold": round(best_thr, 3),
        "val_metrics": val_tuned,
        "test_metrics": test_m,
        "per_category_test": per_category,
        "test_loss": round(test_loss, 4),
        "history": history,
    }

    out_path = save_checkpoint(
        args.out,
        model.cpu(),
        img_size=args.img_size,
        threshold=best_thr,
        ref_gap=args.ref_gap,
        feature_mode=DEFAULT_FEATURE_MODE,
        metrics=test_m,
    )
    metrics_path = out_path.with_name(f"{out_path.stem}_metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== TEST RESULTS (HELD-OUT VIDEOS) ===")
    for k, v in test_m.items():
        print(f"  {k:14s}: {v}")
    if per_category:
        print("\n=== PER-CATEGORY TEST BREAKDOWN ===")
        for cat, cm in per_category.items():
            print(f"  {cat:26s} acc={cm['accuracy']:.3f}  prec={cm['precision']:.3f}  rec={cm['recall']:.3f}  f1={cm['f1']:.3f}")
    print(f"\nSaved checkpoint : {out_path}")
    print(f"Saved metrics    : {metrics_path}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train Stage-2 MotionConfirmCNN on CDnet 2014 or synthetic CCTV clips.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cdnet", default=None, help="Path to CDnet 2014 root directory")
    src.add_argument("--splits", default=None, help="Directory containing train.csv, val.csv, test.csv")
    src.add_argument("--synthetic", action="store_true", help="Train on synthetic multi-video CCTV clips")

    ap.add_argument("--out", default="models/motion_cnn.pt", help="Output model checkpoint path")
    ap.add_argument("--save-splits", default=None, help="Optional directory to save generated CDnet split CSVs")
    ap.add_argument("--categories", nargs="*", default=None, help="Optional CDnet category subset")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--ref-gap", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-fg-pixels", type=int, default=20)
    ap.add_argument("--max-per-video", type=int, default=None)
    ap.add_argument("--synth-videos", type=int, default=8)
    ap.add_argument("--synth-frames", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (use 2 on Google Colab / Linux)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
