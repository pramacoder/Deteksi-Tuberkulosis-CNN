"""
Production Two-Stage v2.2 M-GAP Respiratory Triage Inference Engine (ONNX Runtime + Pure NumPy).

Runs 100% locally on CPU without PyTorch or TensorFlow (~150-250ms per X-ray):
  - Stage 1: Attention U-Net ONNX (256x256) -> hole-filled, dilated, Gaussian-feathered lung mask
  - Bridge : Neutral Lung-Mean Fill (320x320) -> 0% corner markers, 0% shoulders, 0% silhouette cliff
  - Stage 2: DenseNet121 M-GAP ONNX (320x320) -> 4-Class probabilities (Normal, TB, Pneumonia, COVID-19)
  - Explain: Analytical Head-Backprop Multi-Class Grad-CAM in pure NumPy (exact match to PyTorch!)
             + Quantitative Lung-Focus Ratio (LFR) + Anatomical Lung Mask Overlay!
"""

from __future__ import annotations
import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _decode_gray_and_rgb(image_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        rgb = np.array(pil_img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return gray, rgb
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray, rgb


def _build_soft_lung_mask(
    mask_prob: np.ndarray,
    threshold: float = 0.45,
    dilate_px: int = 10,
    feather_sigma: float = 5.0,
    min_area_ratio: float = 0.08,
) -> Tuple[Optional[np.ndarray], Tuple[float, float, float, float], float]:
    h, w = mask_prob.shape[:2]
    binary = (mask_prob >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        top2 = np.argsort(areas)[::-1][:2] + 1
        for lbl_id in top2:
            if stats[lbl_id, cv2.CC_STAT_AREA] >= 0.01 * h * w:
                cleaned[labels == lbl_id] = 1

    lung_area_ratio = float(cleaned.mean())
    if lung_area_ratio < min_area_ratio:
        return None, (0.06, 0.06, 0.94, 0.94), lung_area_ratio

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    cv2.drawContours(filled, contours, -1, color=1, thickness=cv2.FILLED)

    if dilate_px > 0:
        d_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        dilated = cv2.dilate(filled, d_k, iterations=1)
    else:
        dilated = filled

    ys, xs = np.where(dilated > 0)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    pad_x = int(max(x2 - x1, 1) * 0.04)
    pad_y = int(max(y2 - y1, 1) * 0.04)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    roi_box = (round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4))

    soft = dilated.astype(np.float32)
    if feather_sigma > 0:
        soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
        soft = np.maximum(soft, filled.astype(np.float32))
        soft = np.clip(soft, 0.0, 1.0)
    return soft, roi_box, round(lung_area_ratio, 4)


def _crop_rel(img: np.ndarray, box: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 2, int(round(box[0] * w))))
    y1 = max(0, min(h - 2, int(round(box[1] * h))))
    x2 = max(x1 + 2, min(w, int(round(box[2] * w))))
    y2 = max(y1 + 2, min(h, int(round(box[3] * h))))
    return img[y1:y2, x1:x2]


def _encode_png_data_uri(rgb_img: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


def _gelu_grad(z: np.ndarray) -> np.ndarray:
    """Exact derivative of PyTorch's default erf-based GELU(z) = 0.5*z*(1 + erf(z/sqrt(2)))."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    erf_term = np.vectorize(math.erf)(z * inv_sqrt2).astype(np.float32)
    cdf = 0.5 * (1.0 + erf_term)
    pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
    return cdf + z * pdf


class TwoStageTriageV22Engine:
    """Lightweight CPU ONNX Runtime engine for v2.2 Two-Stage M-GAP 4-Class Respiratory Triage."""

    def __init__(self, bundle_dir: str | Path):
        import onnxruntime as ort  # type: ignore

        self.bundle_dir = Path(bundle_dir)
        cfg_path = self.bundle_dir / "triage_inference_config_v22.json"
        self.config: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.class_names: List[str] = self.config["class_names"]
        self.img_size: int = int(self.config.get("img_size", 320))
        self.unet_size: int = 256
        self.tb_threshold: float = float(
            self.config.get("calibrated_tb_screening_threshold", {}).get("threshold", 0.125)
        )
        self.pipeline_version: str = self.config.get("pipeline_version", "2.2.0-mgap-neutral-respiratory-triage")

        s1_path = self.bundle_dir / self.config.get("stage1_unet_onnx", "stage1_lung_unet.onnx")
        s2_path = self.bundle_dir / self.config.get("stage2_mgap_onnx", "stage2_v22_densenet121_mgap.onnx")
        head_path = self.bundle_dir / self.config.get("stage2_head_weights_npz", "stage2_v22_head_weights.npz")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self.sess_stage1 = ort.InferenceSession(str(s1_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.sess_stage2 = ort.InferenceSession(str(s2_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        hw = np.load(head_path)
        self.ln_w = hw["ln_weight"].astype(np.float32)
        self.ln_b = hw["ln_bias"].astype(np.float32)
        self.ln_eps = float(hw["ln_eps"][0])
        self.fc1_w = hw["fc1_weight"].astype(np.float32)
        self.fc1_b = hw["fc1_bias"].astype(np.float32)
        self.fc2_w = hw["fc2_weight"].astype(np.float32)
        self.fc2_b = hw["fc2_bias"].astype(np.float32)

    def _compute_exact_gradcam(
        self,
        gated_feat: np.ndarray,
        pooled: np.ndarray,
        m_f_sum: float,
        target_cls: int,
    ) -> np.ndarray:
        """
        Analytical backward pass through `LayerNorm -> Linear1 -> GELU -> Linear2`
        yielding exact ∂logit[target_cls] / ∂gated_feat with ZERO PyTorch needed!
        """
        x = pooled[0].astype(np.float32)  # (C,)
        mean = float(x.mean())
        var = float(((x - mean) ** 2).mean())
        inv_std = 1.0 / math.sqrt(var + self.ln_eps)
        x_hat = (x - mean) * inv_std
        h_ln = x_hat * self.ln_w + self.ln_b

        z1 = h_ln @ self.fc1_w.T + self.fc1_b  # (256,)

        # Backprop from logit[target_cls]
        d_a1 = self.fc2_w[target_cls]                         # (256,)
        d_z1 = d_a1 * _gelu_grad(z1)                          # (256,)
        d_hln = d_z1 @ self.fc1_w                             # (C,)
        d_xhat = d_hln * self.ln_w                            # (C,)

        # Exact LayerNorm backward
        c_dim = float(x.shape[0])
        d_pooled = (
            inv_std
            / c_dim
            * (c_dim * d_xhat - d_xhat.sum() - x_hat * float((d_xhat * x_hat).sum()))
        )

        # Since pooled = gated_feat.sum(H,W) / m_f_sum, channel Grad-CAM weights are proportional to d_pooled / m_f_sum
        weights = (d_pooled / max(m_f_sum, 1e-6))[:, None, None]  # (C, 1, 1)
        cam = np.sum(weights * gated_feat[0], axis=0)             # (Hf, Wf)
        cam = np.maximum(cam, 0.0).astype(np.float32)
        cam_up = cv2.resize(cam, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        cmin, cmax = float(cam_up.min()), float(cam_up.max())
        if cmax > cmin:
            cam_up = (cam_up - cmin) / (cmax - cmin)
        else:
            cam_up = np.zeros_like(cam_up)
        return cam_up

    def analyze(self, image_bytes: bytes, include_visuals: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        orig_gray, orig_rgb = _decode_gray_and_rgb(image_bytes)

        # --- Stage 1: Attention U-Net Lung Segmentation ---
        u_res = cv2.resize(orig_gray, (self.unet_size, self.unet_size), interpolation=cv2.INTER_AREA)
        u_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u_res)
        u_in = (u_eq.astype(np.float32) / 255.0)[None, None, :, :]
        lung_prob = self.sess_stage1.run(None, {"xray_256": u_in})[0][0, 0]

        soft_mask, roi_box, lung_area_ratio = _build_soft_lung_mask(lung_prob)
        used_unet = soft_mask is not None

        if soft_mask is not None:
            img_crop = _crop_rel(orig_gray, roi_box)
            mask_crop = _crop_rel(soft_mask, roi_box)
            ch, cw = img_crop.shape[:2]
            interp = cv2.INTER_AREA if (ch > self.img_size or cw > self.img_size) else cv2.INTER_LINEAR
            img_res = cv2.resize(img_crop, (self.img_size, self.img_size), interpolation=interp)
            mask_res = cv2.resize(mask_crop, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_res).astype(np.float32)
            core = mask_res >= 0.5
            fill_val = float(np.median(eq[core])) if np.any(core) else float(np.median(eq))
            neutral_u8 = np.clip(eq * mask_res + fill_val * (1.0 - mask_res), 0, 255).astype(np.uint8)
        else:
            img_crop = _crop_rel(orig_gray, roi_box)
            img_res = cv2.resize(img_crop, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            neutral_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_res)
            mask_res = np.ones((self.img_size, self.img_size), dtype=np.float32)

        # --- Stage 2: M-GAP DenseNet121 ONNX Inference ---
        img_f = neutral_u8.astype(np.float32) / 255.0
        rgb_norm = (np.stack([img_f, img_f, img_f], axis=-1) - IMAGENET_MEAN) / IMAGENET_STD
        x_in = np.transpose(rgb_norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
        m_in = mask_res[None, None, :, :].astype(np.float32)

        logits, gated_feat, pooled, m_f_sum = self.sess_stage2.run(
            None, {"x": x_in, "lung_mask": m_in}
        )
        l_vec = logits[0].astype(np.float32)
        l_shift = l_vec - float(l_vec.max())
        probs = np.exp(l_shift) / float(np.exp(l_shift).sum())

        class_probs = {cname: round(float(probs[i]), 6) for i, cname in enumerate(self.class_names)}
        argmax_idx = int(np.argmax(probs))
        argmax_label = self.class_names[argmax_idx]

        tb_idx = self.class_names.index("Tuberculosis") if "Tuberculosis" in self.class_names else 1
        tb_prob = float(probs[tb_idx])
        tb_alert = tb_prob >= self.tb_threshold

        # Clinical screening priority: if TB probability crosses calibrated Recall>=95.5% threshold
        # and argmax was Normal, elevate label to Tuberculosis for safe medical triage!
        final_label = "Tuberculosis" if (tb_alert and argmax_label == "Normal") else argmax_label
        final_idx = self.class_names.index(final_label)
        top_prob = float(probs[final_idx])

        if top_prob >= 0.80:
            confidence = "High"
        elif top_prob >= 0.50:
            confidence = "Medium"
        else:
            confidence = "Low"

        # Analytical Multi-Class Grad-CAM & Lung-Focus Ratio (LFR)
        cam_map = self._compute_exact_gradcam(gated_feat, pooled, float(m_f_sum[0, 0]), final_idx)
        mask_bool = mask_res >= 0.25
        total_e = float(cam_map.sum())
        lfr = round(float(cam_map[mask_bool].sum()) / total_e, 4) if total_e > 1e-8 else 0.0

        # Clinical interpretation copy (Indonesian)
        if final_label == "Tuberculosis":
            summary = (
                f"Terdeteksi pola radiologis indikatif Tuberkulosis (P={tb_prob*100:.1f}%, ambang skrining {self.tb_threshold:.3f}). "
                f"Fokus perhatian model berada {lfr*100:.1f}% di dalam parenkim paru. Disarankan konfirmasi klinis & tes dahak/TCM."
            )
        elif final_label == "Pneumonia":
            summary = (
                f"Terdeteksi pola opasitas/konsolidasi yang konsisten dengan Pneumonia (P={top_prob*100:.1f}%). "
                + ("Perhatian: probabilitas TB juga melewati ambang skrining — lakukan evaluasi silang TB. " if tb_alert else "")
                + f"Fokus Grad-CAM {lfr*100:.1f}% di dalam area paru."
            )
        elif final_label == "COVID-19":
            summary = (
                f"Terdeteksi pola infiltrat/ground-glass opacity indikatif COVID-19 (P={top_prob*100:.1f}%). "
                + ("Perhatian: probabilitas TB juga melewati ambang skrining. " if tb_alert else "")
                + f"Fokus Grad-CAM {lfr*100:.1f}% di dalam area paru."
            )
        else:
            summary = (
                f"Citra paru-paru terklasifikasi Normal (P={top_prob*100:.1f}%) tanpa indikasi TB, Pneumonia, maupun COVID-19 "
                f"yang melewati ambang skrining. Fokus evaluasi {lfr*100:.1f}% di dalam parenkim paru."
            )

        gradcam_uri = None
        lung_mask_uri = None
        if include_visuals:
            # 1. Grad-CAM overlay on clean neutral lung view
            base_rgb = cv2.cvtColor(neutral_u8, cv2.COLOR_GRAY2RGB)
            heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            gradcam_overlay = np.uint8(0.42 * heat + 0.58 * base_rgb)
            gradcam_uri = _encode_png_data_uri(gradcam_overlay)

            # 2. Anatomical Stage-1 Lung Segmentation overlay on original X-Ray
            orig_disp = cv2.resize(orig_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            if soft_mask is not None:
                m_full = cv2.resize(soft_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                green_tint = np.zeros_like(orig_disp)
                green_tint[:, :, 1] = 220
                mask_vis = np.uint8(orig_disp * (1.0 - 0.25 * m_full[:, :, None]) + green_tint * (0.25 * m_full[:, :, None]))
                cnts, _ = cv2.findContours((m_full >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(mask_vis, cnts, -1, (0, 255, 130), 2)
                # Draw tight Stage-1 ROI bounding box
                x1, y1 = int(roi_box[0] * self.img_size), int(roi_box[1] * self.img_size)
                x2, y2 = int(roi_box[2] * self.img_size), int(roi_box[3] * self.img_size)
                cv2.rectangle(mask_vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
                lung_mask_uri = _encode_png_data_uri(mask_vis)
            else:
                lung_mask_uri = _encode_png_data_uri(orig_disp)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "label": final_label,
            "probability": round(top_prob, 6),
            "tb_probability": round(tb_prob, 6),
            "confidence": confidence,
            "threshold_used": self.tb_threshold,
            "pipeline_version": self.pipeline_version,
            "engine_mode": "v22_two_stage_mgap_onnx",
            "class_probabilities": class_probs,
            "tb_screening_alert": tb_alert,
            "lung_focus_ratio": lfr,
            "lung_area_ratio": lung_area_ratio,
            "stage1_mask_used": used_unet,
            "clinical_summary": summary,
            "inference_time_ms": elapsed_ms,
            "gradcam_image": gradcam_uri,
            "lung_mask_image": lung_mask_uri,
        }
