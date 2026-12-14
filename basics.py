"""Core image processing operations implemented from scratch with NumPy."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# Grayscale conversion
def bgr_to_gray(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale using standard luminance weights."""
    if img_bgr.ndim == 2:
        return img_bgr
    b = img_bgr[..., 0].astype(np.float32)
    g = img_bgr[..., 1].astype(np.float32)
    r = img_bgr[..., 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def rgb_to_gray(img_rgb: np.ndarray) -> np.ndarray:
    return bgr_to_gray(img_rgb[..., ::-1])


# 2D correlation / convolution
def _pad(img: np.ndarray, ph: int, pw: int, mode: str) -> np.ndarray:
    if mode == "zeros":
        return np.pad(img, ((ph, ph), (pw, pw)), mode="constant", constant_values=0)
    if mode == "reflect":
        return np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    if mode == "edge":
        return np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    raise ValueError(f"unknown padding mode: {mode}")


def correlate2d_naive(img: np.ndarray, kernel: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """Reference nested-loop 2D correlation (used to verify the vectorized version)."""
    img = img.astype(np.float32)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = _pad(img, ph, pw, pad_mode)
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            acc = 0.0
            for u in range(kh):
                for v in range(kw):
                    acc += padded[i + u, j + v] * kernel[u, v]
            out[i, j] = acc
    return out


def correlate2d(img: np.ndarray, kernel: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """Vectorized 2D correlation using sliding_window_view."""
    img = img.astype(np.float32)
    kernel = kernel.astype(np.float32)
    kh, kw = kernel.shape
    padded = _pad(img, kh // 2, kw // 2, pad_mode)
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijuv,uv->ij", windows, kernel)


def convolve2d(img: np.ndarray, kernel: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """2D convolution (correlation with kernel flipped on both axes)."""
    return correlate2d(img, kernel[::-1, ::-1], pad_mode)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Normalized 2D Gaussian kernel."""
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def gaussian_blur(gray: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    out = convolve2d(gray, gaussian_kernel(size, sigma))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T.copy()


def sobel_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (gradient magnitude, gradient direction in radians)."""
    gx = correlate2d(gray, SOBEL_X)
    gy = correlate2d(gray, SOBEL_Y)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


# Histogram and CDF
def histogram(gray: np.ndarray, bins: int = 256) -> np.ndarray:
    return np.bincount(gray.ravel(), minlength=bins).astype(np.int64)


def cdf_from_hist(hist: np.ndarray) -> np.ndarray:
    return np.cumsum(hist)


# Histogram equalization and Otsu thresholding
def equalize_hist(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalization via CDF lookup table."""
    hist = histogram(gray)
    cdf = cdf_from_hist(hist)
    n = gray.size
    nz = np.nonzero(hist)[0]
    first = nz[0]
    cdf_min = cdf[first]
    if cdf_min == n:
        return gray.copy()
    lut = np.rint((cdf - cdf_min) / float(n - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    lut[:first] = 0
    return lut[gray]


def otsu_threshold(gray: np.ndarray) -> int:
    """Find threshold maximizing between-class variance."""
    hist = histogram(gray).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0
    p = hist / total
    levels = np.arange(256)
    w0 = np.cumsum(p)
    mu_cum = np.cumsum(p * levels)
    mu_total = mu_cum[-1]
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu_cum / w0
        mu1 = (mu_total - mu_cum) / w1
        sigma_b = w0 * w1 * (mu0 - mu1) ** 2
    sigma_b = np.nan_to_num(sigma_b, nan=0.0)
    return int(np.argmax(sigma_b))


def apply_threshold(gray: np.ndarray, t: float) -> np.ndarray:
    return (gray > t).astype(np.uint8)
