"""Main CCTV recording pipeline: Stage-1 motion detection + Stage-2 confirmation.

Example:
    python pipeline.py --video demo/demo.mp4 --out out --model models/motion_cnn.pt --baseline --truth demo/demo_truth.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

import basics as B
from motion import MotionDetector


@dataclass
class Config:
    camera_id: str = "cam1"
    detect_width: int = 160
    lowres_width: int = 320
    pre_event_sec: float = 3.0
    hang_sec: float = 1.5
    segment_sec: float = 600.0
    min_confirm_area: int = 30
    # Stage-1 parameters
    k: float = 4.0
    min_thr: float = 0.002
    slow_min_thr: float = 0.004
    warmup: int = 30
    ref_gap: int = 40
    equalize: bool = False
    # Stage-2 optional CNN checkpoint (None falls back to area check)
    model_path: str | None = None
    cnn_thr: float | None = None


class FrameBuffer:
    """Rolling buffer holding the last N seconds of full-res frames."""

    def __init__(self, seconds: float, fps: float):
        self.buf = deque(maxlen=max(1, int(seconds * fps)))

    def push(self, idx: int, frame: np.ndarray):
        self.buf.append((idx, frame))

    def dump(self):
        return list(self.buf)

    def clear(self):
        self.buf.clear()


class AuditLog:
    """CSV log recording each stored and idle segment."""
    FIELDS = ["segment", "decision", "reason", "start_frame", "end_frame",
              "start_ts", "end_ts", "max_score", "max_slow_score", "file"]

    def __init__(self, path: Path):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()
        self.n = 0

    def add(self, **row):
        self.n += 1
        row.setdefault("segment", self.n)
        for k in self.FIELDS:
            row.setdefault(k, "")
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


class Stage2:
    """Event confirmation: uses trained MotionConfirmCNN if provided, else rule-based area check."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cnn = None
        if cfg.model_path:
            from cnn_model import CNNStage2Predictor
            self.cnn = CNNStage2Predictor(cfg.model_path, threshold=cfg.cnn_thr)
            print(f"[stage2] CNN confirmation loaded: {cfg.model_path} (thr={self.cnn.threshold:.2f})")
        else:
            print("[stage2] rule-based confirmation (area check)")

    def confirm(
        self,
        boxes: list,
        curr_gray: np.ndarray | None = None,
        prev_gray: np.ndarray | None = None,
        ref_gray: np.ndarray | None = None,
    ) -> tuple[bool, str]:
        if self.cnn is not None and curr_gray is not None:
            return self.cnn.confirm(curr_gray, prev_gray, ref_gray)
        big = max((b["area"] for b in boxes), default=0)
        return big >= self.cfg.min_confirm_area, f"rule(area={big})"


def make_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


# ------------------------------------------------------------------ main loop
def run(
    video: str | int,
    out: str,
    cfg: Config,
    baseline: bool = False,
    truth: str | None = None,
    show: bool = False,
    max_sec: float | None = None,
) -> dict:
    out = Path(out)
    low_dir = out / "low_quality"
    high_dir = out / "high_quality"
    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)
    for old in list(low_dir.glob("*.mp4")) + list(high_dir.glob("*.mp4")):
        old.unlink()

    is_cam = isinstance(video, int)
    if is_cam:
        cap = cv2.VideoCapture(video, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(video)
    else:
        cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {'camera ' + str(video) if is_cam else video}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = raw_fps if (raw_fps and 5.0 <= raw_fps <= 60.0) else 20.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if W <= 0 or H <= 0:
        ok0, f0 = cap.read()
        if not ok0:
            cap.release()
            raise SystemExit("camera opened but failed to read initial frame")
        H, W = f0.shape[:2]
    dw, dh = cfg.detect_width, int(round(H * cfg.detect_width / W))
    lw, lh = cfg.lowres_width, int(round(H * cfg.lowres_width / W))

    det = MotionDetector(k=cfg.k, min_thr=cfg.min_thr, slow_min_thr=cfg.slow_min_thr,
                         warmup=cfg.warmup, ref_gap=cfg.ref_gap, equalize=cfg.equalize)
    stage2 = Stage2(cfg)
    gray_history: deque[np.ndarray] = deque(maxlen=cfg.ref_gap + 1)
    buf = FrameBuffer(cfg.pre_event_sec, fps)
    log = AuditLog(out / "audit_log.csv")
    hang_frames = int(cfg.hang_sec * fps)
    seg_frames = int(cfg.segment_sec * fps)

    low_writers, low_files = None, []
    base_writer = make_writer(out / "baseline_full.mp4", fps, (W, H)) if baseline else None

    state = "IDLE"
    ev_file = high_dir / f"{cfg.camera_id}_high_quality.mp4"
    ev_writer, ev_start, last_active = None, 0, 0
    ev_reason, ev_max, ev_max_slow = "", 0.0, 0.0
    idle_start, idle_max, idle_max_slow = 0, 0.0, 0.0
    hd_frames = set()
    n_ev = 0
    stage2_calls = 0
    last_stage2_tag = "idle"
    t0 = time.time()
    idx = -1
    win_name = "CCTV Adaptive Motion Detection (Press Q to Stop)"
    if is_cam:
        # Discard initial dark/auto-exposure settling frames from webcam startup
        for _ in range(10):
            cap.read()
        print(f"[camera] opened webcam {video} ({W}x{H} @ {fps:.1f}fps). Press 'q' in preview window to stop, 'e' to toggle night-eq.")

    def close_event(end_idx):
        nonlocal idle_start, idle_max, idle_max_slow
        log.add(decision="stored_hd", reason=ev_reason, start_frame=ev_start, end_frame=end_idx,
                start_ts=f"{ev_start / fps:.2f}", end_ts=f"{end_idx / fps:.2f}",
                max_score=f"{ev_max:.4f}", max_slow_score=f"{ev_max_slow:.4f}", file=ev_file.name)
        idle_start, idle_max, idle_max_slow = end_idx + 1, 0.0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1

        # ---- ALWAYS: low-res continuous stream (rotating segments)
        if idx % seg_frames == 0:
            if low_writers:
                low_writers.release()
            lf = low_dir / f"{cfg.camera_id}_{idx // seg_frames:03d}.mp4"
            low_files.append(lf)
            low_writers = make_writer(lf, fps, (lw, lh))
        low_writers.write(cv2.resize(frame, (lw, lh), interpolation=cv2.INTER_AREA))
        if base_writer is not None:
            base_writer.write(frame)

        # ---- STAGE 1 (cheap) on every frame
        small = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
        gray_small = B.bgr_to_gray(small)
        r = det.process(gray_small)
        if state == "RECORDING":
            ev_max, ev_max_slow = max(ev_max, r.score), max(ev_max_slow, r.slow_score)

        # ---- STAGE 2: CNN or rule-based confirmation only on candidates
        confirmed, reason = False, ""
        if r.candidate:
            stage2_calls += 1
            prev_g = gray_history[-1] if gray_history else None
            ref_g = gray_history[0] if gray_history else None
            curr_g = B.equalize_hist(gray_small) if cfg.equalize else gray_small
            confirmed, why = stage2.confirm(r.boxes, curr_gray=curr_g, prev_gray=prev_g, ref_gray=ref_g)
            kind = "fast" if r.fast_motion else "slow"
            reason = f"{kind}_motion+{why}"
            last_stage2_tag = f"{'CONFIRMED' if confirmed else 'rejected'} {why}"
        gray_history.append(B.equalize_hist(gray_small) if cfg.equalize else gray_small)

        # ---- state machine
        if state == "IDLE":
            if confirmed:
                pre = buf.dump()                                   # pre-event frames
                start_idx = pre[0][0] if pre else idx
                if start_idx > idle_start:
                    log.add(decision="low_res_only", reason="no_confirmed_motion",
                            start_frame=idle_start, end_frame=start_idx - 1,
                            start_ts=f"{idle_start / fps:.2f}", end_ts=f"{(start_idx - 1) / fps:.2f}",
                            max_score=f"{idle_max:.4f}", max_slow_score=f"{idle_max_slow:.4f}")
                n_ev += 1
                if ev_writer is None:
                    ev_writer = make_writer(ev_file, fps, (W, H))
                for i, f in pre:
                    ev_writer.write(f); hd_frames.add(i)
                buf.clear()
                ev_writer.write(frame); hd_frames.add(idx)
                state, ev_start, last_active, ev_reason = "RECORDING", start_idx, idx, reason
                ev_max, ev_max_slow = r.score, r.slow_score
            else:
                idle_max, idle_max_slow = max(idle_max, r.score), max(idle_max_slow, r.slow_score)
                buf.push(idx, frame)
        else:  # RECORDING
            ev_writer.write(frame); hd_frames.add(idx)
            if confirmed or r.candidate:
                last_active = idx
            if idx - last_active > hang_frames:
                close_event(idx)
                state = "IDLE"

        if show:
            vis = frame.copy()
            sx, sy = W / float(dw), H / float(dh)
            box_col = (0, 0, 255) if state == "RECORDING" else (0, 220, 255)
            for b in r.boxes:
                x1, y1 = int(b["x"] * sx), int(b["y"] * sy)
                x2, y2 = int((b["x"] + b["w"]) * sx), int((b["y"] + b["h"]) * sy)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)
            # Dark HUD banner
            cv2.rectangle(vis, (0, 0), (W, 58), (20, 20, 20), -1)
            badge_col = (0, 0, 255) if state == "RECORDING" else (0, 200, 0)
            badge = "REC HD" if state == "RECORDING" else ("WARMUP" if not det.fast_thr.calibrated else "IDLE (LOWRES)")
            cv2.putText(vis, f"[{badge}]  Events:{n_ev}  Score:{r.score:.4f}/{r.thr:.4f}  Slow:{r.slow_score:.4f}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_col, 2)
            cur_fps = (idx + 1) / max(1e-3, time.time() - t0)
            cv2.putText(vis, f"Stage2:{last_stage2_tag}  |  NightEQ:{'ON' if cfg.equalize else 'OFF'}  |  {cur_fps:.1f} FPS  |  [Q]uit [E]q",
                        (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("e"), ord("E")):
                cfg.equalize = not cfg.equalize
                det.equalize = cfg.equalize
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        if max_sec is not None and (time.time() - t0) >= max_sec:
            break

    if show:
        cv2.destroyAllWindows()

    if state == "RECORDING":
        close_event(idx)
    elif idx >= idle_start:
        log.add(decision="low_res_only", reason="no_confirmed_motion", start_frame=idle_start, end_frame=idx,
                start_ts=f"{idle_start / fps:.2f}", end_ts=f"{idx / fps:.2f}",
                max_score=f"{idle_max:.4f}", max_slow_score=f"{idle_max_slow:.4f}")
    if ev_writer is not None:
        ev_writer.release()
    if low_writers:
        low_writers.release()
    if base_writer is not None:
        base_writer.release()
    cap.release(); log.close()
    elapsed = time.time() - t0
    total = idx + 1

    # Summary report
    size = lambda paths: sum(os.path.getsize(p) for p in paths if os.path.exists(p))
    low_sz = size(low_files)
    ev_sz = size(high_dir.glob("*.mp4"))
    rep = dict(frames=total, fps=round(fps, 2), events=n_ev, hd_frames=len(hd_frames),
               hd_frame_pct=round(100 * len(hd_frames) / max(1, total), 1),
               stage2_calls=stage2_calls, stage2_call_pct=round(100 * stage2_calls / max(1, total), 1),
               processing_fps=round(total / max(1e-6, elapsed), 1),
               low_quality_MB=round(low_sz / 1e6, 2), high_quality_MB=round(ev_sz / 1e6, 2),
               stored_total_MB=round((low_sz + ev_sz) / 1e6, 2))
    if baseline:
        base_sz = os.path.getsize(out / "baseline_full.mp4")
        rep["baseline_MB"] = round(base_sz / 1e6, 2)
        rep["storage_saved_pct"] = round(100 * (1 - (low_sz + ev_sz) / max(1, base_sz)), 1)
    if truth:
        with open(truth) as f:
            t = json.load(f)
        gt = set(t["event_frames"])
        rep["event_recall_pct"] = round(100 * len(gt & hd_frames) / max(1, len(gt)), 1)
        rep["hd_frames_without_event"] = len(hd_frames - gt)
        rep["events_total_truth"] = len(t["events"])
        rep["events_caught"] = sum(any(f in hd_frames for f in range(e["start"], e["end"])) for e in t["events"])
    with open(out / "report.json", "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", default=None, help="input video file path")
    src.add_argument("--camera", type=int, default=None, help="webcam index (e.g. 0)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--baseline", action="store_true", help="also write full-res baseline video for size comparison")
    ap.add_argument("--truth", default=None, help="ground-truth JSON path for recall evaluation")
    ap.add_argument("--equalize", action="store_true", help="enable histogram equalization for dark footage")
    ap.add_argument("--model", default=None, help="optional Stage-2 CNN checkpoint (e.g. models/motion_cnn.pt)")
    ap.add_argument("--cnn-thr", type=float, default=None, help="override CNN confirmation probability threshold")
    ap.add_argument("--show", action="store_true", help="show live preview window (enabled by default for webcam)")
    ap.add_argument("--max-sec", type=float, default=None, help="optional auto-stop duration in seconds")
    args = ap.parse_args()
    cfg = Config(equalize=args.equalize, model_path=args.model, cnn_thr=args.cnn_thr)
    source = args.camera if args.camera is not None else args.video
    show = args.show or (args.camera is not None)
    rep = run(source, args.out, cfg, args.baseline, args.truth, show=show, max_sec=args.max_sec)
    print("\n=== REPORT ===")
    for k, v in rep.items():
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
