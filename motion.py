"""Stage-1 motion detection and segmentation using NumPy operations from basics.py.

Processes each frame through Gaussian blur, frame differencing (fast adjacent-frame
and slow reference-frame branches), Otsu thresholding, binary morphology, connected
components, and a robust sliding-window adaptive threshold.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

import basics as B


# Binary morphology
def erode(mask: np.ndarray, k: int = 3) -> np.ndarray:
    ker = np.ones((k, k), np.float32)
    s = B.correlate2d(mask.astype(np.float32), ker, pad_mode="zeros")
    return (s >= k * k - 0.5).astype(np.uint8)


def dilate(mask: np.ndarray, k: int = 3) -> np.ndarray:
    ker = np.ones((k, k), np.float32)
    s = B.correlate2d(mask.astype(np.float32), ker, pad_mode="zeros")
    return (s > 0.5).astype(np.uint8)


def opening(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """Erosion followed by dilation to remove isolated noise specks."""
    return dilate(erode(mask, k), k)


def closing(mask: np.ndarray, k: int = 3) -> np.ndarray:
    return erode(dilate(mask, k), k)


# Connected component labeling
def connected_components(mask: np.ndarray, min_area: int = 1, connectivity: int = 8):
    """Segment binary mask into labeled connected components via BFS flood fill."""
    h, w = mask.shape
    labels = np.zeros((h, w), np.int32)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    ys, xs = np.nonzero(mask)
    cur = 0
    boxes = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        cur += 1
        labels[y0, x0] = cur
        q = deque([(y0, x0)])
        pixels = []
        while q:
            y, x = q.popleft()
            pixels.append((y, x))
            for dy, dx in nbrs:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = cur
                    q.append((ny, nx))
        area = len(pixels)
        if area < min_area:
            for y, x in pixels:
                labels[y, x] = 0
            continue
        py = [p[0] for p in pixels]
        px = [p[1] for p in pixels]
        boxes.append(dict(label=cur, x=min(px), y=min(py),
                          w=max(px) - min(px) + 1, h=max(py) - min(py) + 1, area=area))
    return labels, boxes


# Adaptive frame-level threshold
class AdaptiveThreshold:
    """Sliding-window adaptive threshold using median + k * 1.4826 * MAD.

    Only updates on non-motion frames so sustained events do not inflate the baseline.
    Using median/MAD with an upper cap prevents single exposure spikes from breaking calibration.
    """

    def __init__(self, window: int = 300, k: float = 4.0, min_thr: float = 0.002,
                 warmup: int = 30, max_thr: float = 0.05):
        self.window = deque(maxlen=window)
        self.k, self.min_thr, self.max_thr, self.warmup = k, min_thr, max_thr, warmup
        self.n_seen = 0
        self.thr = min_thr

    @property
    def calibrated(self) -> bool:
        return self.n_seen >= self.warmup

    def decide(self, score: float) -> bool:
        self.n_seen += 1
        is_motion = self.calibrated and score > self.thr
        if not is_motion:
            self.window.append(score)
            arr = np.fromiter(self.window, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            sigma = 1.4826 * mad
            self.thr = float(np.clip(med + self.k * sigma, self.min_thr, self.max_thr))
        return is_motion


# Stage-1 detector
@dataclass
class StageOneResult:
    score: float = 0.0
    slow_score: float = 0.0
    thr: float = 0.0
    slow_thr: float = 0.0
    pixel_thr: float = 0.0
    fast_motion: bool = False
    slow_motion: bool = False
    candidate: bool = False
    boxes: list = field(default_factory=list)
    mask: np.ndarray | None = None


class MotionDetector:
    """Lightweight Stage-1 motion filter run on every downscaled frame."""

    def __init__(self, blur_size=5, blur_sigma=1.0, pix_floor=12, pix_ceil=40, morph_k=3,
                 min_area=12, k=4.0, min_thr=0.002, warmup=30, window=300,
                 ref_gap=40, slow_min_thr=0.004, equalize=False):
        self.blur_size, self.blur_sigma = blur_size, blur_sigma
        self.pix_floor, self.pix_ceil = pix_floor, pix_ceil
        self.morph_k, self.min_area, self.equalize = morph_k, min_area, equalize
        self.prev = None
        self.history = deque(maxlen=ref_gap + 1)
        self.fast_thr = AdaptiveThreshold(window, k, min_thr, warmup, max_thr=0.05)
        self.slow_thr = AdaptiveThreshold(window, k, slow_min_thr, warmup, max_thr=0.08)
        self.ref_gap = ref_gap

    def _moving_mask(self, a: np.ndarray, b: np.ndarray):
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)
        t = B.otsu_threshold(diff)
        t = int(np.clip(t, self.pix_floor, self.pix_ceil))
        mask = B.apply_threshold(diff, t)
        mask = opening(mask, self.morph_k)
        return mask, t

    def process(self, gray_small: np.ndarray) -> StageOneResult:
        g = B.equalize_hist(gray_small) if self.equalize else gray_small
        g = B.gaussian_blur(g, self.blur_size, self.blur_sigma)
        res = StageOneResult()
        if self.prev is None:
            self.prev = g
            self.history.append(g)
            return res

        # Fast motion: current vs previous frame
        mask, t = self._moving_mask(g, self.prev)
        labels, boxes = connected_components(mask, self.min_area)
        res.score = float((labels > 0).sum()) / labels.size
        res.pixel_thr, res.boxes, res.mask = float(t), boxes, (labels > 0).astype(np.uint8)
        res.fast_motion = self.fast_thr.decide(res.score)
        res.thr = self.fast_thr.thr

        # Slow motion: current vs older reference frame
        if len(self.history) > self.ref_gap:
            ref = self.history[0]
            smask, _ = self._moving_mask(g, ref)
            slabels, sboxes = connected_components(smask, self.min_area)
            res.slow_score = float((slabels > 0).sum()) / slabels.size
            res.slow_motion = self.slow_thr.decide(res.slow_score)
            res.slow_thr = self.slow_thr.thr
            if res.slow_motion and not res.fast_motion:
                res.boxes = sboxes
                res.mask = (slabels > 0).astype(np.uint8)

        res.candidate = res.fast_motion or res.slow_motion
        self.prev = g
        self.history.append(g)
        return res
