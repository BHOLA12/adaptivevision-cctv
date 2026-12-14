"""Generate a synthetic CCTV clip (demo/demo.mp4) and ground-truth JSON for testing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480


def background(rng):
    base = np.linspace(60, 120, W, dtype=np.float32)[None, :] * np.ones((H, 1), np.float32)
    base += np.linspace(0, 25, H, dtype=np.float32)[:, None]
    cv2.rectangle(base, (50, 300), (200, 460), 40, -1)           # building
    cv2.rectangle(base, (430, 340), (600, 470), 150, -1)         # wall
    return base


def render_clip(n_frames, seed, events, tree=True, night=False):
    """events: list of dict(kind='fast'|'slow', start, end). Returns frames, per-frame label."""
    rng = np.random.default_rng(seed)
    bg = background(rng)
    if night:
        bg *= 0.35
    frames, labels = [], []
    for n in range(n_frames):
        f = bg.copy()
        f *= 1.0 + 0.01 * np.sin(n / 15.0)                       # slow lighting flicker
        if tree:                                                 # swaying tree = environmental motion
            sway = int(6 * np.sin(n / 3.0))
            cv2.circle(f, (330 + sway, 150), 38, 25, -1)
            cv2.circle(f, (300 + sway // 2, 175), 25, 30, -1)
        lab = 0
        for ev in events:
            if ev["start"] <= n < ev["end"]:
                t = (n - ev["start"]) / max(1, ev["end"] - ev["start"])
                if ev["kind"] == "fast":
                    x = int(-60 + t * (W + 120)); y = 380
                    cv2.rectangle(f, (x, y), (x + 55, y + 45), 235, -1)
                else:                                            # slow: ~0.4 px / frame
                    x = int(ev.get("x0", 220) + (n - ev["start"]) * 0.4); y = 250
                    cv2.rectangle(f, (x, y), (x + 40, y + 70), 230, -1)
                lab = 1
        f += rng.normal(0, 2.5, f.shape)                         # sensor noise
        f = np.clip(f, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        labels.append(lab)
    return frames, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("demo"))
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Build demo video with one fast and one slow event
    events = [dict(kind="fast", start=200, end=290), dict(kind="slow", start=700, end=880, x0=220)]
    frames, labels = render_clip(1200, seed=1, events=events)
    vw = cv2.VideoWriter(str(args.out / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    with open(args.out / "demo_truth.json", "w") as f:
        json.dump(dict(fps=args.fps, n_frames=len(frames), events=events,
                       event_frames=[i for i, l in enumerate(labels) if l]), f, indent=1)
    print(f"wrote {args.out/'demo.mp4'}  ({len(frames)} frames, events: {events})")



if __name__ == "__main__":
    main()
