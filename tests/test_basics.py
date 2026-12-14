"""Verify our from-scratch functions against OpenCV.  Run:  python tests/test_basics.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import basics as B

rng = np.random.default_rng(0)
# natural-ish test image: smooth gradients + noise + a bright square
img = (np.linspace(0, 200, 120)[None, :] * np.ones((90, 1)) + rng.normal(0, 8, (90, 120)))
img[30:60, 40:80] += 40
img = np.clip(img, 0, 255).astype(np.uint8)
color = np.stack([img, np.clip(img * 0.8, 0, 255).astype(np.uint8), np.clip(img * 0.6, 0, 255).astype(np.uint8)], -1)


def check(name, ours, ref, tol):
    d = float(np.max(np.abs(ours.astype(np.float64) - ref.astype(np.float64))))
    print(f"{'PASS' if d <= tol else 'FAIL'}  {name:34s} max diff = {d:.4f} (tol {tol})")
    return d <= tol


ok = True
# 1. grayscale
ok &= check("grayscale", B.bgr_to_gray(color), cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), 1)

# 2. convolution
k = B.gaussian_kernel(5, 1.2)
ok &= check("correlate2d (fast) vs filter2D", B.correlate2d(img, k),
            cv2.filter2D(img.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT_101), 1e-3)
small = img[:20, :25]
ok &= check("naive loops == fast version", B.correlate2d_naive(small, k), B.correlate2d(small, k), 1e-3)
ok &= check("sobel x vs cv2.Sobel", B.correlate2d(img, B.SOBEL_X),
            cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101), 1e-3)
ok &= check("gaussian blur vs cv2 (same kernel)", B.gaussian_blur(img, 5, 1.2),
            cv2.GaussianBlur(img, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101), 1)

# 3. histogram
ok &= check("histogram", B.histogram(img), cv2.calcHist([img], [0], None, [256], [0, 256]).ravel(), 0)

# 4. equalization + otsu
ok &= check("equalize_hist", B.equalize_hist(img), cv2.equalizeHist(img), 1)
t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
ok &= check("otsu threshold", np.array(B.otsu_threshold(img)), np.array(t_cv), 1)

print("\nALL PASSED" if ok else "\nSOME TESTS FAILED")
sys.exit(0 if ok else 1)
