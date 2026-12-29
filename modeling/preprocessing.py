"""
Anti-Clever-Hans X-Ray Preprocessing & Domain-Invariance Augmentation.

Shared identically between Google Colab training and production serving (zero train/serve skew):
  1. Safe 88% central crop fallback (when no Stage-1 lung mask is supplied) OR tight Stage-1
     anatomical Lung ROI crop with 12% margin + optional soft outer-background attenuation.
  2. Resize to target resolution using anti-aliased `INTER_AREA` **BEFORE** CLAHE so native
     resolution differences (256px JPG vs 512px PNG vs 1024px) never leak into CLAHE grid artifacts.
  3. Standardized CLAHE (clipLimit=2.0, tileGridSize=(8, 8)) on standardized resolution.
  4. Training-time Anti-Shortcut Augmentation:
     - Random downscale-upscale (0.50x..1.00x) + random JPEG recompression (quality 50..95)
       applied identically across ALL classes so PNG vs JPG sharpness cannot be exploited!
     - Mild affine (rotation +/-10 deg, translation +/-5%, scale 0.92..1.08), horizontal flip,
       and brightness/contrast jitter.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_xray_grayscale(path: str | Path) -> np.ndarray:
    """Robust grayscale X-ray loader supporting PNG, JPG, WebP, and Unicode paths."""
    p = Path(path)
    raw = p.read_bytes()
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        with Image.open(p) as pil_im:
            img = np.array(pil_im.convert("L"))
    if img is None or img.size == 0:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def extract_lung_roi_box(
    mask_prob: np.ndarray,
    threshold: float = 0.5,
    margin_ratio: float = 0.12,
    min_area_ratio: float = 0.08,
) -> Tuple[float, float, float, float]:
    """
    Convert a predicted lung probability mask (H, W) into a normalized tight bounding box
    `(x1_rel, y1_rel, x2_rel, y2_rel)` in [0.0, 1.0] with anatomical padding margin.
    Falls back safely to centered 88% crop (0.06, 0.06, 0.94, 0.94) if mask collapses.
    """
    h, w = mask_prob.shape[:2]
    binary = (mask_prob >= threshold).astype(np.uint8)

    # Keep two largest connected components (left & right lungs) to suppress isolated corner specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        top2 = np.argsort(areas)[::-1][:2] + 1
        cleaned = np.zeros_like(binary)
        for lbl_id in top2:
            if stats[lbl_id, cv2.CC_STAT_AREA] >= 0.01 * h * w:
                cleaned[labels == lbl_id] = 1
        binary = cleaned

    area_ratio = float(binary.mean())
    if area_ratio < min_area_ratio:
        return (0.06, 0.06, 0.94, 0.94)

    ys, xs = np.where(binary > 0)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())

    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)
    pad_x = int(bw * margin_ratio)
    pad_y = int(bh * margin_ratio)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    return (
        round(x1 / w, 4),
        round(y1 / h, 4),
        round(x2 / w, 4),
        round(y2 / h, 4),
    )


def crop_by_relative_box(
    img_gray: np.ndarray,
    roi_box: Optional[Tuple[float, float, float, float]] = None,
    fallback_fraction: float = 0.88,
) -> np.ndarray:
    """Crop grayscale image using normalized ROI box (x1, y1, x2, y2) or safe central fraction."""
    h, w = img_gray.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        x1 = max(0, min(w - 2, int(round(roi_box[0] * w))))
        y1 = max(0, min(h - 2, int(round(roi_box[1] * h))))
        x2 = max(x1 + 2, min(w, int(round(roi_box[2] * w))))
        y2 = max(y1 + 2, min(h, int(round(roi_box[3] * h))))
        if (x2 - x1) >= int(w * 0.25) and (y2 - y1) >= int(h * 0.25):
            return img_gray[y1:y2, x1:x2]

    crop_h = max(2, int(round(h * fallback_fraction)))
    crop_w = max(2, int(round(w * fallback_fraction)))
    sy = (h - crop_h) // 2
    sx = (w - crop_w) // 2
    return img_gray[sy : sy + crop_h, sx : sx + crop_w]


def apply_domain_invariance_aug(
    img_u8: np.ndarray,
    rng: np.random.Generator,
    p_jpeg: float = 0.60,
    p_res_jitter: float = 0.50,
    p_affine: float = 0.70,
    p_hflip: float = 0.50,
    p_contrast: float = 0.60,
) -> np.ndarray:
    """
    Training-only Anti-Clever-Hans augmentation:
      - Random downscale->upscale & random JPEG compression destroy native PNG vs JPG shortcuts!
      - Geometric & intensity perturbations improve cross-hospital generalization.
    """
    out = img_u8.copy()
    h, w = out.shape[:2]

    # 1. Resolution jitter (simulates 256px / 180px low-res hospital exports on high-res PNGs)
    if rng.random() < p_res_jitter:
        scale = float(rng.uniform(0.55, 0.95))
        sh, sw = max(64, int(h * scale)), max(64, int(w * scale))
        down = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. Simulated JPEG compression artifacts (destroys PNG vs JPG domain shortcut!)
    if rng.random() < p_jpeg:
        q = int(rng.integers(50, 96))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                out = dec

    # 3. Horizontal flip (valid for respiratory opacity/TB/Pneumonia/COVID screening)
    if rng.random() < p_hflip:
        out = cv2.flip(out, 1)

    # 4. Mild affine (rotation +/-10 deg, shift +/-5%, scale 0.92..1.08)
    if rng.random() < p_affine:
        angle = float(rng.uniform(-10.0, 10.0))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-0.05, 0.05) * w)
        ty = float(rng.uniform(-0.05, 0.05) * h)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # 5. Mild brightness/contrast jitter
    if rng.random() < p_contrast:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return out


def preprocess_xray_for_triage(
    img_gray: np.ndarray,
    img_size: int = 256,
    roi_box: Optional[Tuple[float, float, float, float]] = None,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
    return_3ch_normalized: bool = True,
) -> np.ndarray:
    """
    Canonical Anti-Clever-Hans Preprocessing Pipeline:
      Step 1: Crop to Stage-1 Lung ROI box (or safe 88% central crop fallback).
      Step 2: Resize to (img_size, img_size) BEFORE CLAHE (INTER_AREA for downscale).
      Step 3: Optional training-time domain-invariance augmentation (JPEG + res jitter + affine).
      Step 4: Apply standardized CLAHE (clipLimit=2.0, tileGridSize=(8,8)) on target grid.
      Step 5: Convert to 3-channel CHW float32 tensor normalized with ImageNet stats
              (for DenseNet121 / ConvNeXt / EfficientNet pretrained backbones).
    """
    cropped = crop_by_relative_box(img_gray, roi_box=roi_box, fallback_fraction=0.88)

    ch, cw = cropped.shape[:2]
    interp = cv2.INTER_AREA if (ch > img_size or cw > img_size) else cv2.INTER_LINEAR
    resized = cv2.resize(cropped, (img_size, img_size), interpolation=interp)

    if augment:
        if rng is None:
            rng = np.random.default_rng()
        resized = apply_domain_invariance_aug(resized, rng)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(resized)

    if not return_3ch_normalized:
        return (eq.astype(np.float32) / 255.0)[None, :, :]

    # 3-channel pseudo-RGB (CHW) with ImageNet normalization
    img_f = eq.astype(np.float32) / 255.0
    rgb = np.stack([img_f, img_f, img_f], axis=-1)  # (H, W, 3)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)  # (3, H, W)
