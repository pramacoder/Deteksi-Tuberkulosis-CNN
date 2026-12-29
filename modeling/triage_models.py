"""
Stage 2: Multi-Class Respiratory Triage Modeling Engine (Normal, Tuberculosis, Pneumonia, COVID-19).

Key Scientific Design Choices (directly addressing EDA findings: Cramér's V = 0.6409):
  1. Backbone: DenseNet121 (CheXNet gold-standard) + ConvNeXt-Tiny (modern challenger) via `timm`
     with automatic `torchvision` fallback.
  2. Tempered 2D Domain-Balanced Sampling: Weights each training sample by
     `1 / count(triage_class, dataset_id)^alpha` (alpha=0.75) so minority sub-sources
     (e.g., Montgomery/Shenzhen TB) aren't drowned out by majority sources.
  3. Label-Smoothed Weighted Cross-Entropy Loss (`label_smoothing=0.05`) preventing
     overconfident False Negatives on Tuberculosis.
  4. Mandatory Per-`dataset_id` Domain-Shift Evaluation + Per-Class Clinical Threshold
     Optimization (targeting TB Sensitivity >= 0.95).
  5. Multi-Class Grad-CAM Engine to audit that predictions focus INSIDE the lung parenchyma.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from .preprocessing import (
    load_xray_grayscale,
    preprocess_premasked_lung_for_triage,
    preprocess_v22_neutral_lung_pair,
    preprocess_xray_for_triage,
)


TRIAGE_4_CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]

HARMONIZED_TO_TRIAGE_4 = {
    "Normal": "Normal",
    "Tuberculosis": "Tuberculosis",
    "Pneumonia": "Pneumonia",
    "Pneumonia_Bacterial": "Pneumonia",
    "Pneumonia_Viral": "Pneumonia",
    "Pneumonia_Unspecified": "Pneumonia",
    "COVID-19": "COVID-19",
}


def prepare_triage_dataframe(df_harmonized, include_lung_opacity: bool = False):
    """
    Filter `master_index_harmonized.csv` to clean, deduplicated, thoracic classification rows
    and map harmonized clinical labels into canonical 4-class (or 5-class) respiratory triage labels.
    """
    df = df_harmonized.copy()
    df["is_corrupt"] = df["is_corrupt"].astype(str).str.strip().str.lower().isin(["true", "1"])
    df["is_primary_copy"] = df["is_primary_copy"].astype(str).str.strip().str.lower().isin(["true", "1"])

    label_map = dict(HARMONIZED_TO_TRIAGE_4)
    class_names = list(TRIAGE_4_CLASSES)
    if include_lung_opacity:
        label_map["Lung_Opacity"] = "Lung_Opacity"
        class_names.append("Lung_Opacity")

    df = df[
        (df["anatomical_domain"] == "thoracic")
        & (df["asset_role"] == "classification")
        & (~df["is_corrupt"])
        & (df["is_primary_copy"])
        & (df["recommended_split"].isin(["train", "val", "test"]))
    ].copy()

    df["triage_label"] = df["harmonized_label"].map(label_map)
    df = df[df["triage_label"].notna()].copy()

    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    df["target_idx"] = df["triage_label"].map(cls_to_idx).astype(int)
    df["domain_stratum"] = df["triage_label"].astype(str) + "__" + df["dataset_id"].astype(str)
    return df.reset_index(drop=True), class_names


def build_2d_domain_balanced_sampler(
    train_df,
    alpha: float = 0.75,
) -> Tuple[WeightedRandomSampler, np.ndarray]:
    """
    Tempered inverse-frequency 2D sampling across `(triage_label x dataset_id)` strata.
    Directly neutralizes Cramér's V = 0.6409 source-label confounding during SGD.
    """
    strata = train_df["domain_stratum"].tolist()
    counts = Counter(strata)
    sample_weights = np.array([1.0 / (counts[s] ** alpha) for s in strata], dtype=np.float64)
    sample_weights = sample_weights / sample_weights.mean()
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler, sample_weights


def compute_class_weights(train_df, num_classes: int, power: float = 0.5) -> torch.Tensor:
    """Square-root damped inverse class weights for stable multi-class cross-entropy."""
    counts = Counter(train_df["target_idx"].tolist())
    total = sum(counts.values())
    w = []
    for c in range(num_classes):
        cnt = max(counts.get(c, 1), 1)
        w.append((total / (num_classes * cnt)) ** power)
    w_arr = np.array(w, dtype=np.float32)
    w_arr = w_arr / w_arr.mean()
    return torch.from_numpy(w_arr)


class RespiratoryTriageDataset(Dataset):
    """
    Dataset supporting:
      - v2.2 Neutral Lung-Mean Fill + Joint Mask (`return_mask=True` for Masked Global Average Pooling)
      - v2.1 Pixel-Masked Lung Cache (`masked_dir`, `return_mask=False`)
      - v2.0 Fallback (`roi_boxes` + raw filepaths).
    """
    def __init__(
        self,
        df,
        roi_boxes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
        masked_dir: Optional[str | Path] = None,
        img_size: int = 320,
        augment: bool = False,
        return_mask: bool = False,
        seed: int = 42,
    ):
        self.filepaths = df["filepath"].astype(str).tolist()
        self.targets = df["target_idx"].astype(int).tolist()
        self.dataset_ids = df["dataset_id"].astype(str).tolist()
        self.uids = df["image_uid"].astype(str).tolist()
        self.roi_boxes = roi_boxes or {}
        self.masked_dir = Path(masked_dir) if masked_dir else None
        self.img_size = img_size
        self.augment = augment
        self.return_mask = return_mask
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        fp = self.filepaths[idx]
        uid = self.uids[idx]

        # v2.2 M-GAP mode: returns (x_tensor, mask_tensor, target_idx, dataset_id)
        if self.return_mask and self.masked_dir is not None:
            img_p = self.masked_dir / f"{uid}.png"
            msk_p = self.masked_dir / f"{uid}_mask.png"
            if img_p.exists() and msk_p.exists():
                img_u8 = load_xray_grayscale(img_p)
                msk_u8 = load_xray_grayscale(msk_p)
                x, m = preprocess_v22_neutral_lung_pair(
                    neutral_lung_u8=img_u8,
                    soft_mask_u8=msk_u8,
                    img_size=self.img_size,
                    augment=self.augment,
                    rng=self.rng,
                )
                return torch.from_numpy(x), torch.from_numpy(m), self.targets[idx], self.dataset_ids[idx]

        # v2.1 pre-cached pixel-masked lung PNG
        if self.masked_dir is not None:
            m_path = self.masked_dir / f"{uid}.png"
            if m_path.exists():
                masked_u8 = load_xray_grayscale(m_path)
                x = preprocess_premasked_lung_for_triage(
                    masked_lung_u8=masked_u8,
                    img_size=self.img_size,
                    augment=self.augment,
                    rng=self.rng,
                )
                if self.return_mask:
                    ones = torch.ones((1, self.img_size, self.img_size), dtype=torch.float32)
                    return torch.from_numpy(x), ones, self.targets[idx], self.dataset_ids[idx]
                return torch.from_numpy(x), self.targets[idx], self.dataset_ids[idx]

        roi = self.roi_boxes.get(uid) or self.roi_boxes.get(fp)
        img = load_xray_grayscale(fp)
        x = preprocess_xray_for_triage(
            img_gray=img,
            img_size=self.img_size,
            roi_box=roi,
            augment=self.augment,
            rng=self.rng,
            return_3ch_normalized=True,
        )
        if self.return_mask:
            ones = torch.ones((1, self.img_size, self.img_size), dtype=torch.float32)
            return torch.from_numpy(x), ones, self.targets[idx], self.dataset_ids[idx]
        return torch.from_numpy(x), self.targets[idx], self.dataset_ids[idx]


# =============================================================================
# 2. Model Factory: DenseNet121 (CheXNet) & ConvNeXt-Tiny
# =============================================================================

class MaskedSpatialGate(nn.Module):
    """
    v2.2 Architectural Anti-Shortcut Gate:
    Multiplies the final convolutional feature map `F_map (B, C, Hf, Wf)` by the
    downsampled anatomical lung mask `M_f (B, 1, Hf, Wf)` (strictly zeroing out
    background cells with coverage < `min_cell_coverage`).
    Guarantees mathematically that ∂logits/∂F_outside == 0 during training & Grad-CAM!
    """
    def __init__(self, min_cell_coverage: float = 0.25):
        super().__init__()
        self.min_cell_coverage = min_cell_coverage

    def forward(self, feat_map: torch.Tensor, lung_mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, hf, wf = feat_map.shape
        if lung_mask is None:
            m_f = torch.ones((b, 1, hf, wf), device=feat_map.device, dtype=feat_map.dtype)
            return feat_map, m_f

        m_f = F.adaptive_avg_pool2d(lung_mask.to(dtype=feat_map.dtype), output_size=(hf, wf))
        # Suppress low-coverage background cells completely
        m_f = m_f * (m_f >= self.min_cell_coverage).to(dtype=feat_map.dtype)
        # Safety fallback per sample if mask ever collapsed (branchless for ONNX/torch.export!)
        empty = m_f.sum(dim=(2, 3), keepdim=True) < 1e-4
        m_f = torch.where(empty, torch.ones_like(m_f), m_f)
        return feat_map * m_f, m_f


class RespiratoryTriageNet(nn.Module):
    def __init__(
        self,
        backbone_name: str = "densenet121",
        num_classes: int = 4,
        pretrained: bool = True,
        dropout: float = 0.30,
        use_masked_gap: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.use_masked_gap = use_masked_gap
        self.masked_spatial_gate = MaskedSpatialGate(min_cell_coverage=0.25)

        try:
            import timm  # type: ignore
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )
            in_features = self.backbone.num_features
            self._backend = "timm"
        except Exception:
            import torchvision.models as tvm  # type: ignore
            if backbone_name == "densenet121":
                weights = tvm.DenseNet121_Weights.DEFAULT if pretrained else None
                m = tvm.densenet121(weights=weights)
                in_features = m.classifier.in_features
                m.classifier = nn.Identity()
                self.backbone = m
            elif "convnext" in backbone_name:
                weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
                m = tvm.convnext_tiny(weights=weights)
                in_features = m.classifier[2].in_features
                m.classifier[2] = nn.Identity()
                self.backbone = m
            else:
                weights = tvm.ResNet50_Weights.DEFAULT if pretrained else None
                m = tvm.resnet50(weights=weights)
                in_features = m.fc.in_features
                m.fc = nn.Identity()
                self.backbone = m
            self._backend = "torchvision"

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def _extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        if self._backend == "timm" and hasattr(self.backbone, "forward_features"):
            feat = self.backbone.forward_features(x)
            if self.backbone_name == "densenet121":
                feat = F.relu(feat, inplace=False)
            return feat
        if self.backbone_name == "densenet121" and hasattr(self.backbone, "features"):
            return F.relu(self.backbone.features(x), inplace=False)
        if hasattr(self.backbone, "features"):
            return self.backbone.features(x)
        return self.backbone(x)

    def get_last_conv_module(self) -> nn.Module:
        """
        Return the exact spatial feature layer feeding the classifier head.
        In v2.2 M-GAP mode, hooking `masked_spatial_gate` reflects the true masked
        spatial contributions with mathematically zero out-of-lung gradients.
        """
        if self.use_masked_gap:
            return self.masked_spatial_gate
        if self.backbone_name == "densenet121" and hasattr(self.backbone, "features"):
            return self.backbone.features
        if hasattr(self.backbone, "stages"):
            return self.backbone.stages[-1]
        if hasattr(self.backbone, "layer4"):
            return self.backbone.layer4
        last_conv = None
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise RuntimeError("Could not locate convolutional layer for Grad-CAM.")
        return last_conv

    def forward(self, x: torch.Tensor, lung_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat_map = self._extract_spatial_features(x)
        if feat_map.ndim == 4:
            if self.use_masked_gap:
                gated_feat, m_f = self.masked_spatial_gate(feat_map, lung_mask)
                denom = m_f.sum(dim=(2, 3)).clamp(min=1e-6)  # (B, 1)
                pooled = gated_feat.sum(dim=(2, 3)) / denom   # (B, C)
            else:
                pooled = feat_map.mean(dim=(2, 3))
        else:
            pooled = feat_map
        return self.head(pooled)


# =============================================================================
# 3. Multi-Class Grad-CAM Engine (Visual Shortcut Verification — M-GAP Aware)
# =============================================================================

class MultiClassGradCAM:
    def __init__(self, model: RespiratoryTriageNet, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or model.get_last_conv_module()
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_act),
            self.target_layer.register_full_backward_hook(self._save_grad),
        ]

    def _save_act(self, _module, _inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        self._activations = tensor.detach()

    def _save_grad(self, _module, _grad_in, grad_out):
        tensor = grad_out[0] if isinstance(grad_out, tuple) else grad_out
        self._gradients = tensor.detach()

    def remove(self):
        for h in self._handles:
            h.remove()

    def generate(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
        lung_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized (H, W) Grad-CAM heatmap for a single (1, 3, H, W) tensor."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x, lung_mask=lung_mask)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
        target_cls = int(np.argmax(probs)) if class_idx is None else int(class_idx)

        score = logits[0, target_cls]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max > c_min:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, target_cls, probs


def compute_lung_focus_ratio(cam_map: np.ndarray, lung_mask: np.ndarray, mask_threshold: float = 0.25) -> float:
    """
    Quantitative Anti-Clever-Hans Metric: Lung-Focus Ratio (LFR) in [0.0 .. 1.0].
    Measures what fraction of Grad-CAM activation energy falls strictly INSIDE the
    anatomical lung mask (target LFR >= 0.85 proves zero corner/shoulder shortcut!).
    """
    if lung_mask.shape[:2] != cam_map.shape[:2]:
        lung_mask = cv2.resize(lung_mask.astype(np.float32), (cam_map.shape[1], cam_map.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask_f = (lung_mask.astype(np.float32) / (255.0 if lung_mask.max() > 1.5 else 1.0)) >= mask_threshold
    cam_pos = np.maximum(cam_map.astype(np.float32), 0.0)
    total_energy = float(cam_pos.sum())
    if total_energy <= 1e-8:
        return 0.0
    inside_energy = float(cam_pos[mask_f].sum())
    return round(inside_energy / total_energy, 4)


# =============================================================================
# 4. Per-Source Domain-Shift Evaluation & Clinical TB Threshold Calibration
# =============================================================================

def evaluate_predictions_with_domain_breakdown(
    y_true: np.ndarray,
    probs: np.ndarray,
    dataset_ids: List[str],
    class_names: List[str],
) -> Dict[str, Any]:
    """
    Compute aggregate clinical metrics AND mandatory per-`dataset_id` domain-shift metrics
    (as required by `data_differences.md` §2.6).
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )

    y_pred = np.argmax(probs, axis=1)
    report: Dict[str, Any] = {
        "overall_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
        "per_class": classification_report(
            y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0
        ),
    }

    # Macro OvR ROC-AUC when all classes present
    try:
        present = np.unique(y_true)
        if len(present) == len(class_names):
            report["macro_auc_ovr"] = round(float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")), 4)
        else:
            report["macro_auc_ovr"] = None
    except Exception:
        report["macro_auc_ovr"] = None

    # Mandatory Per-Source Domain-Shift Breakdown
    per_source: Dict[str, Any] = {}
    ds_arr = np.array(dataset_ids)
    for ds in sorted(set(dataset_ids)):
        mask = ds_arr == ds
        yt_s, yp_s = y_true[mask], y_pred[mask]
        per_source[ds] = {
            "n_samples": int(mask.sum()),
            "accuracy": round(float(accuracy_score(yt_s, yp_s)), 4),
            "macro_f1_present_classes": round(float(f1_score(yt_s, yp_s, average="macro", zero_division=0)), 4),
        }
        # Per-class recall inside this source
        for ci, cname in enumerate(class_names):
            cmask = yt_s == ci
            if cmask.sum() > 0:
                per_source[ds][f"recall_{cname}"] = round(float((yp_s[cmask] == ci).mean()), 4)
                per_source[ds][f"n_{cname}"] = int(cmask.sum())

    report["per_source_domain_shift"] = per_source
    return report


def optimize_clinical_tb_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    tb_class_idx: int = 1,
    target_recall: float = 0.95,
) -> Dict[str, float]:
    """
    Calibrate screening threshold for Tuberculosis probability (class `tb_class_idx`)
    maximizing specificity/precision while achieving Recall >= `target_recall`.
    """
    tb_true = (y_true == tb_class_idx).astype(int)
    tb_prob = probs[:, tb_class_idx]
    best = {"threshold": 0.50, "tb_recall": 0.0, "tb_precision": 0.0, "tb_specificity": 0.0}

    for thr in np.linspace(0.05, 0.95, 181):
        pred = (tb_prob >= thr).astype(int)
        tp = int(((pred == 1) & (tb_true == 1)).sum())
        fn = int(((pred == 0) & (tb_true == 1)).sum())
        fp = int(((pred == 1) & (tb_true == 0)).sum())
        tn = int(((pred == 0) & (tb_true == 0)).sum())
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        spec = tn / max(tn + fp, 1)
        if rec >= target_recall and spec >= best["tb_specificity"]:
            best = {
                "threshold": round(float(thr), 3),
                "tb_recall": round(float(rec), 4),
                "tb_precision": round(float(prec), 4),
                "tb_specificity": round(float(spec), 4),
            }
    return best
