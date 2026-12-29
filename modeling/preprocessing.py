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


def build_soft_lung_mask(
    mask_prob: np.ndarray,
    threshold: float = 0.45,
    dilate_px: int = 10,
    feather_sigma: float = 5.0,
    min_area_ratio: float = 0.08,
) -> Tuple[Optional[np.ndarray], Tuple[float, float, float, float]]:
    """
    Build a clinically safe, smooth pixel-level lung mask from Stage-1 U-Net probabilities:
      1. Keep the 2 largest connected components (left & right lungs) — kills corner specks.
      2. Morphological close + internal hole fill — preserves dense white TB/Pneumonia
         consolidations & cavities inside the lung that U-Net might otherwise leave as holes.
      3. Dilate by `dilate_px` to preserve pleural walls & costophrenic angles.
      4. Gaussian feather edges (`feather_sigma`) to avoid sharp binary border artifacts.
    Returns `(soft_mask_float32_in_0_1, tight_roi_box)` or `(None, fallback_box)` if mask fails.
    """
    h, w = mask_prob.shape[:2]
    binary = (mask_prob >= threshold).astype(np.uint8)

    # 1. Keep up to 2 largest lung components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        top2 = np.argsort(areas)[::-1][:2] + 1
        for lbl_id in top2:
            if stats[lbl_id, cv2.CC_STAT_AREA] >= 0.01 * h * w:
                cleaned[labels == lbl_id] = 1

    if float(cleaned.mean()) < min_area_ratio:
        return None, (0.06, 0.06, 0.94, 0.94)

    # 2. Morphological closing + contour hole-filling (protects dense TB/Pneumonia opacities!)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    cv2.drawContours(filled, contours, -1, color=1, thickness=cv2.FILLED)

    # 3. Dilate slightly to retain pleural border & costophrenic recesses
    if dilate_px > 0:
        d_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        dilated = cv2.dilate(filled, d_k, iterations=1)
    else:
        dilated = filled

    # Tight bounding box around the dilated lungs (+4% tight margin only — NO outer corners!)
    ys, xs = np.where(dilated > 0)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    pad_x = int(max(x2 - x1, 1) * 0.04)
    pad_y = int(max(y2 - y1, 1) * 0.04)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    roi_box = (round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4))

    # 4. Soft Gaussian feathering
    soft = dilated.astype(np.float32)
    if feather_sigma > 0:
        soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
        # Keep interior lung core solidly at 1.0 while feathering only the outer transition band
        soft = np.maximum(soft, filled.astype(np.float32))
        soft = np.clip(soft, 0.0, 1.0)

    return soft, roi_box


def apply_pixel_lung_mask_and_crop(
    img_gray: np.ndarray,
    mask_prob: Optional[np.ndarray],
    img_size: int = 256,
    bg_attenuation: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    v2.1 Anti-Clever-Hans Pixel-Level Soft Lung Masking:
      1. Build hole-filled, dilated, feathered lung mask from Stage-1 U-Net `mask_prob`.
      2. Crop BOTH image and soft mask tightly around the lungs (eliminating shoulders & corners).
      3. Resize to `(img_size, img_size)` using `INTER_AREA` BEFORE CLAHE.
      4. Apply CLAHE (`clipLimit=2.0, grid=8x8`) so contrast is normalized on lung tissue,
         then zero-out (`bg_attenuation=0.0`) all pixels outside the soft lung mask —
         physically destroying 100% of "L"/"R"/"П"/"Λ"/"PORTABLE" markers & shoulder shortcuts!
    Returns `(masked_u8_256, cropped_soft_mask_u8_256, used_unet_mask)`.
    """
    if mask_prob is None:
        cropped = crop_by_relative_box(img_gray, roi_box=None, fallback_fraction=0.88)
        resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
        return eq, np.full((img_size, img_size), 255, dtype=np.uint8), False

    soft_mask, roi_box = build_soft_lung_mask(mask_prob)
    if soft_mask is None:
        cropped = crop_by_relative_box(img_gray, roi_box=None, fallback_fraction=0.88)
        resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
        return eq, np.full((img_size, img_size), 255, dtype=np.uint8), False

    # Crop both original X-ray and soft mask to the exact same normalized lung ROI
    img_crop = crop_by_relative_box(img_gray, roi_box=roi_box)
    mh, mw = soft_mask.shape[:2]
    mx1, my1 = max(0, int(round(roi_box[0] * mw))), max(0, int(round(roi_box[1] * mh)))
    mx2, my2 = min(mw, max(mx1 + 2, int(round(roi_box[2] * mw)))), min(mh, max(my1 + 2, int(round(roi_box[3] * mh))))
    mask_crop = soft_mask[my1:my2, mx1:mx2]

    ch, cw = img_crop.shape[:2]
    interp = cv2.INTER_AREA if (ch > img_size or cw > img_size) else cv2.INTER_LINEAR
    img_res = cv2.resize(img_crop, (img_size, img_size), interpolation=interp)
    mask_res = cv2.resize(mask_crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # Apply CLAHE before masking so zero background does not distort local CLAHE histograms,
    # then zero-out outer pixels cleanly
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_res)
    eff_mask = np.clip(bg_attenuation + (1.0 - bg_attenuation) * mask_res, 0.0, 1.0)
    masked_u8 = np.clip(eq.astype(np.float32) * eff_mask, 0, 255).astype(np.uint8)
    mask_u8 = np.clip(mask_res * 255.0, 0, 255).astype(np.uint8)
    return masked_u8, mask_u8, True


def apply_neutral_lung_mask_and_crop(
    img_gray: np.ndarray,
    mask_prob: Optional[np.ndarray],
    img_size: int = 320,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    v2.2 Anti-Silhouette-Shortcut Neutral Lung-Mean Fill + Tight Lung Crop:
      1. Build hole-filled, dilated (10px), feathered (sigma=5) soft lung mask from Stage-1 U-Net.
      2. Tight-crop BOTH image and mask around the lungs (eliminating shoulders & corners).
      3. Resize BOTH to `(img_size, img_size)` using `INTER_AREA` BEFORE CLAHE.
      4. Apply CLAHE (`clipLimit=2.0, grid=8x8`), compute per-image `lung_median` inside the
         lung core (`mask >= 0.5`), and blend:
             `neutral_img = eq * soft_mask + lung_median * (1 - soft_mask)`
         This eliminates BOTH corner/shoulder markers AND the artificial black-to-gray
         silhouette cliff that caused COVID-19 edge shortcuts in v2.1!
    Returns `(neutral_lung_u8, soft_mask_u8, used_unet_mask)`.
    """
    if mask_prob is None:
        cropped = crop_by_relative_box(img_gray, roi_box=None, fallback_fraction=0.88)
        resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
        return eq, np.full((img_size, img_size), 255, dtype=np.uint8), False

    soft_mask, roi_box = build_soft_lung_mask(mask_prob, threshold=0.45, dilate_px=10, feather_sigma=5.0)
    if soft_mask is None:
        cropped = crop_by_relative_box(img_gray, roi_box=None, fallback_fraction=0.88)
        resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
        return eq, np.full((img_size, img_size), 255, dtype=np.uint8), False

    img_crop = crop_by_relative_box(img_gray, roi_box=roi_box)
    mh, mw = soft_mask.shape[:2]
    mx1, my1 = max(0, int(round(roi_box[0] * mw))), max(0, int(round(roi_box[1] * mh)))
    mx2, my2 = min(mw, max(mx1 + 2, int(round(roi_box[2] * mw)))), min(mh, max(my1 + 2, int(round(roi_box[3] * mh))))
    mask_crop = soft_mask[my1:my2, mx1:mx2]

    ch, cw = img_crop.shape[:2]
    interp = cv2.INTER_AREA if (ch > img_size or cw > img_size) else cv2.INTER_LINEAR
    img_res = cv2.resize(img_crop, (img_size, img_size), interpolation=interp)
    mask_res = cv2.resize(mask_crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_res).astype(np.float32)
    lung_core = mask_res >= 0.5
    fill_val = float(np.median(eq[lung_core])) if np.any(lung_core) else float(np.median(eq))

    neutral = eq * mask_res + fill_val * (1.0 - mask_res)
    neutral_u8 = np.clip(neutral, 0, 255).astype(np.uint8)
    mask_u8 = np.clip(mask_res * 255.0, 0, 255).astype(np.uint8)
    return neutral_u8, mask_u8, True


def apply_joint_image_mask_aug(
    img_u8: np.ndarray,
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    p_jpeg: float = 0.60,
    p_res_jitter: float = 0.50,
    p_affine: float = 0.70,
    p_hflip: float = 0.50,
    p_contrast: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    v2.2 Joint Geometric + Domain-Invariance Augmentation for (neutral_lung_img, lung_mask).
    Applies identical horizontal flip and affine matrix M to BOTH image and mask so
    Masked Global Average Pooling (M-GAP) remains 100% spatially aligned during training!
    """
    out = img_u8.copy()
    m_out = mask_u8.copy()
    h, w = out.shape[:2]

    core = m_out >= 127
    fill_val = int(round(float(np.median(out[core])))) if np.any(core) else 128

    # 1. Resolution jitter (image only)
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

    # 3. Joint Horizontal Flip
    if rng.random() < p_hflip:
        out = cv2.flip(out, 1)
        m_out = cv2.flip(m_out, 1)

    # 4. Joint Mild Affine (exact same M for image and lung mask!)
    if rng.random() < p_affine:
        angle = float(rng.uniform(-10.0, 10.0))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-0.05, 0.05) * w)
        ty = float(rng.uniform(-0.05, 0.05) * h)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill_val)
        m_out = cv2.warpAffine(m_out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 5. Mild brightness/contrast jitter blended cleanly with mask
    if rng.random() < p_contrast:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        mf = m_out.astype(np.float32) / 255.0
        jittered = np.clip(out.astype(np.float32) * alpha + beta, 0, 255)
        new_fill = float(np.clip(fill_val * alpha + beta, 0, 255))
        out = np.clip(jittered * mf + new_fill * (1.0 - mf), 0, 255).astype(np.uint8)

    # 6. Mild neutral-fill random cutout inside image (prevents overfitting to single regions)
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 3))):
            ph = int(rng.integers(max(8, h // 16), max(12, h // 8)))
            pw = int(rng.integers(max(8, w // 16), max(12, w // 8)))
            cy = int(rng.integers(0, max(1, h - ph)))
            cx = int(rng.integers(0, max(1, w - pw)))
            out[cy : cy + ph, cx : cx + pw] = fill_val

    return out, m_out


def preprocess_v22_neutral_lung_pair(
    neutral_lung_u8: np.ndarray,
    soft_mask_u8: np.ndarray,
    img_size: int = 320,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    v2.2 Stage-2 Loader returning BOTH:
      - `x`: (3, img_size, img_size) ImageNet-normalized float32 neutral-filled lung tensor
      - `m`: (1, img_size, img_size) float32 soft lung mask in [0.0, 1.0] for M-GAP
    """
    img = neutral_lung_u8
    msk = soft_mask_u8
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if msk.shape[0] != img_size or msk.shape[1] != img_size:
        msk = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    if augment:
        if rng is None:
            rng = np.random.default_rng()
        img, msk = apply_joint_image_mask_aug(img, msk, rng)

    img_f = img.astype(np.float32) / 255.0
    rgb = np.stack([img_f, img_f, img_f], axis=-1)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    x_chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
    m_chw = (msk.astype(np.float32) / 255.0)[None, :, :]
    return x_chw, m_chw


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

    # 5. Mild brightness/contrast jitter (preserving zero-masked background!)
    if rng.random() < p_contrast:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        fg = out > 3
        jittered = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        out = np.where(fg, jittered, 0).astype(np.uint8)

    # 6. Mild Random Cutout (1-2 small patches) to prevent lung-outline memorization
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 3))):
            ph = int(rng.integers(max(8, h // 16), max(12, h // 8)))
            pw = int(rng.integers(max(8, w // 16), max(12, w // 8)))
            cy = int(rng.integers(0, max(1, h - ph)))
            cx = int(rng.integers(0, max(1, w - pw)))
            out[cy : cy + ph, cx : cx + pw] = 0

    return out


def preprocess_premasked_lung_for_triage(
    masked_lung_u8: np.ndarray,
    img_size: int = 256,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Fast Stage-2 loader for pre-cached v2.1 pixel-masked lung PNGs (already cropped,
    resized, CLAHE-equalized, and zero-masked outside the lungs).
    Applies anti-shortcut augmentation (JPEG + res jitter + affine + cutout) while keeping
    masked outer background strictly zeroed!
    """
    img = masked_lung_u8
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)

    if augment:
        if rng is None:
            rng = np.random.default_rng()
        img = apply_domain_invariance_aug(img, rng)

    img_f = img.astype(np.float32) / 255.0
    rgb = np.stack([img_f, img_f, img_f], axis=-1)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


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
