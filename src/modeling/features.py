"""Hand-crafted features for the linear baseline: color, texture (LBP) and gradients (HOG).

Segmentation and shape features from the course lesson are left out: covers fill the whole image,
so there is no object on a plain background to segment.

Vector layout (FEATURE_LENGTH = 594):
    HSV histograms   32  (H 16 bins, S 8, V 8; each normalized to sum 1)
    color statistics 12  (mean and std of R, G, B, H, S, V)
    LBP histogram    10  (uniform LBP, P=8, R=1)
    HOG             540  (gray resized to 96x64, 16x16 cells, 2x2 blocks, 9 orientations)
"""

from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize

HSV_BINS = (16, 8, 8)
LBP_P, LBP_R = 8, 1
HOG_SHAPE = (96, 64)
FEATURE_LENGTH = sum(HSV_BINS) + 12 + (LBP_P + 2) + 540


def _hsv_histograms(hsv: np.ndarray) -> np.ndarray:
    hists = [
        np.histogram(hsv[..., c], bins=bins, range=(0.0, 1.0))[0]
        for c, bins in enumerate(HSV_BINS)
    ]
    return np.concatenate([h / max(h.sum(), 1) for h in hists])


def _color_stats(rgb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    pixels = np.concatenate([rgb.reshape(-1, 3), hsv.reshape(-1, 3)], axis=1)
    return np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)])


def _lbp_histogram(gray: np.ndarray) -> np.ndarray:
    gray_u8 = (gray * 255).astype(np.uint8)
    codes = local_binary_pattern(gray_u8, LBP_P, LBP_R, method="uniform")
    hist = np.bincount(codes.astype(int).ravel(), minlength=LBP_P + 2)
    return hist / max(hist.sum(), 1)


def _hog(gray: np.ndarray) -> np.ndarray:
    small = resize(gray, HOG_SHAPE, anti_aliasing=True)
    return hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)


def extract_features(image: np.ndarray) -> np.ndarray:
    """One HWC uint8 RGB image -> float vector of length FEATURE_LENGTH."""
    rgb = image.astype(np.float64) / 255.0
    hsv = rgb2hsv(rgb)
    gray = rgb2gray(rgb)
    vec = np.concatenate([_hsv_histograms(hsv), _color_stats(rgb, hsv), _lbp_histogram(gray), _hog(gray)])
    return vec.astype(np.float32)


def extract_features_batch(X: np.ndarray) -> np.ndarray:
    return np.stack([extract_features(img) for img in X])
