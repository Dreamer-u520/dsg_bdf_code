# -*- coding: utf-8 -*-
"""Structural condition map construction (Section 2.4, Eq.(7) input C).

The structural condition graph C in R^{h x w x k} with k=3 channels encodes
outline boundary, symmetry-axis distribution, and layout density. OpenCV is
used for Canny edge extraction when available; a pure-PIL fallback is provided.
"""
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False


def _canny_edges(img, low=60, high=140):
    if _HAS_CV2:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(gray, low, high).astype(np.float32) / 255.0
    # fallback: gradient magnitude threshold
    gray = np.mean(img, axis=2)
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return (mag > np.percentile(mag, 92)).astype(np.float32)


def _symmetry_axis(img):
    """Estimate vertical/horizontal symmetry-axis strength via self-correlation."""
    gray = np.mean(img, axis=2).astype(np.float32)
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    h, w = gray.shape
    vert = np.abs(np.correlate(gray[:, w // 2:].mean(axis=0),
                               gray[:, :w // 2][:, ::-1].mean(axis=0),
                               mode="valid")).mean()
    horz = np.abs(np.correlate(gray[h // 2:].mean(axis=1),
                               gray[:h // 2][::-1].mean(axis=1),
                               mode="valid")).mean()
    axis = np.zeros_like(gray)
    c = min(1.0, 0.5 * (vert + horz))
    axis[:, w // 2] = c
    axis[h // 2, :] = c
    return axis


def _layout_density(img, sigma=2.0):
    """Local structure density via smoothed gradient energy."""
    gray = np.mean(img, axis=2).astype(np.float32)
    gy, gx = np.gradient(gray)
    energy = np.sqrt(gx ** 2 + gy ** 2)
    from scipy.ndimage import gaussian_filter
    density = gaussian_filter(energy, sigma)
    density = (density - density.min()) / (density.max() - density.min() + 1e-6)
    return density


def build_structure_map(image):
    """Build the 3-channel structural condition map C.

    Args:
        image: np.uint8 array (h, w, 3)
    Returns:
        float32 array (3, h, w) with channels [outline, symmetry, density]
    """
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    outline = _canny_edges(image)
    symmetry = _symmetry_axis(image)
    density = _layout_density(image)
    return np.stack([outline, symmetry, density], axis=0).astype(np.float32)


def add_noise_to_structure(struct_map, noise_level=0.0, occlusion=0.0):
    """Perturb the structure map for robustness experiments."""
    out = struct_map.copy()
    if noise_level > 0:
        noise = np.random.normal(0, noise_level, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 1)
    if occlusion > 0:
        h, w = out.shape[1:]
        bh, bw = int(h * occlusion), int(w * occlusion)
        y0 = np.random.randint(0, h - bh + 1)
        x0 = np.random.randint(0, w - bw + 1)
        out[:, y0:y0 + bh, x0:x0 + bw] = 0.0
    return out
