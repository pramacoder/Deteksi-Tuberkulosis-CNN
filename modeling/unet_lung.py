"""
Stage 1: Residual Attention U-Net for Thoracic Lung Segmentation & ROI Extraction.

Purpose:
  Eliminates Cramér's V = 0.6409 domain shortcuts ("PORTABLE"/"L"/"R" corner markers,
  hospital framing borders, pediatric vs adult body-frame bias) by accurately segmenting
  left & right lung fields using the 22,849 paired lung masks collected in Tahap 1
  (`covid19_radiography` + `shenzhen_montgomery_masks`).
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from .preprocessing import load_xray_grayscale


# =============================================================================
# 1. Architecture: Compact Residual Attention U-Net (~7.8M params, fast on T4)
# =============================================================================

class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class AttentionGate(nn.Module):
    """Additive Attention Gate (Oktay et al., Attention U-Net) focusing on lung boundaries."""
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(f_g, f_int, kernel_size=1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x = nn.Sequential(nn.Conv2d(f_l, f_int, kernel_size=1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, kernel_size=1, bias=True), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.act(self.W_g(g) + self.W_x(x)))
        return x * alpha


class LungAttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 1, base_ch: int = 32):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16

        self.enc1 = ResConvBlock(in_channels, c1)
        self.enc2 = ResConvBlock(c1, c2)
        self.enc3 = ResConvBlock(c2, c3, dropout=0.1)
        self.enc4 = ResConvBlock(c3, c4, dropout=0.15)
        self.bottleneck = ResConvBlock(c4, c5, dropout=0.2)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.att4 = AttentionGate(c4, c4, c4 // 2)
        self.dec4 = ResConvBlock(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.att3 = AttentionGate(c3, c3, c3 // 2)
        self.dec3 = ResConvBlock(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(c2, c2, c2 // 2)
        self.dec2 = ResConvBlock(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.att1 = AttentionGate(c1, c1, c1 // 2)
        self.dec1 = ResConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.att4(d4, e4)], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], dim=1))
        return self.head(d1)


# =============================================================================
# 2. Loss & Segmentation Metrics (BCEWithLogits + Soft Dice Loss)
# =============================================================================

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


@torch.no_grad()
def compute_dice_iou(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Tuple[float, float]:
    preds = (torch.sigmoid(logits) >= threshold).float()
    dims = (1, 2, 3)
    inter = (preds * targets).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    tgt_sum = targets.sum(dim=dims)
    dice = ((2.0 * inter + 1e-6) / (pred_sum + tgt_sum + 1e-6)).mean().item()
    iou = ((inter + 1e-6) / (pred_sum + tgt_sum - inter + 1e-6)).mean().item()
    return float(dice), float(iou)


# =============================================================================
# 3. Exact Image <-> Lung-Mask Pair Resolver (COVID-19 Radiography & Shenzhen/Montgomery)
# =============================================================================

def pair_images_and_lung_masks(df_harmonized) -> List[Dict[str, str]]:
    """
    Pair X-ray image paths with their exact binary lung mask paths from `master_index_harmonized.csv`.
    Supports:
      - `covid19_radiography`: `<Class>/images/COVID-1.png` <-> `<Class>/masks/COVID-1.png`
      - `shenzhen_montgomery_masks`: `CXR_png/CHNCXR_0001_0.png` <-> `masks/CHNCXR_0001_0_mask.png`
        (or identical stem inside `masks/`).
    """
    mask_rows = df_harmonized[df_harmonized["asset_role"] == "segmentation_mask"]
    img_rows = df_harmonized[
        (df_harmonized["asset_role"] != "segmentation_mask")
        & (~df_harmonized["is_corrupt"])
        & (df_harmonized["is_primary_copy"])
    ]

    # Build lookup index: (dataset_id, normalized_stem) -> mask_filepath
    mask_index: Dict[Tuple[str, str], str] = {}
    for row in mask_rows.itertuples(index=False):
        ds = str(row.dataset_id)
        fp = str(row.filepath)
        stem = Path(fp).stem.lower()
        clean_stem = stem[:-5] if stem.endswith("_mask") else stem
        mask_index[(ds, stem)] = fp
        mask_index[(ds, clean_stem)] = fp

    pairs: List[Dict[str, str]] = []
    for row in img_rows.itertuples(index=False):
        ds = str(row.dataset_id)
        fp = str(row.filepath)
        stem = Path(fp).stem.lower()
        mask_fp = mask_index.get((ds, stem))

        # Direct sibling fallback for covid19_radiography: replace /images/ with /masks/
        if mask_fp is None and "/images/" in fp.replace("\\", "/"):
            cand = fp.replace("\\", "/").replace("/images/", "/masks/")
            if Path(cand).exists():
                mask_fp = cand

        if mask_fp and Path(fp).exists() and Path(mask_fp).exists():
            pairs.append({
                "dataset_id": ds,
                "image_path": fp,
                "mask_path": mask_fp,
                "split": str(getattr(row, "recommended_split", "train")),
                "label": str(getattr(row, "harmonized_label", "Unknown")),
            })
    return pairs


class LungSegmentationDataset(Dataset):
    """Fast PyTorch Dataset yielding standardized (1, S, S) CLAHE X-ray & (1, S, S) binary mask."""
    def __init__(self, pairs: List[Dict[str, str]], img_size: int = 256, augment: bool = False, seed: int = 42):
        self.pairs = pairs
        self.img_size = img_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.pairs[idx]
        img = load_xray_grayscale(rec["image_path"])
        mask = load_xray_grayscale(rec["mask_path"])

        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask > 127).astype(np.uint8)

        if self.augment:
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                mask_bin = cv2.flip(mask_bin, 1)
            if self.rng.random() < 0.6:
                angle = float(self.rng.uniform(-12.0, 12.0))
                scale = float(self.rng.uniform(0.90, 1.10))
                M = cv2.getRotationMatrix2D((self.img_size / 2.0, self.img_size / 2.0), angle, scale)
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                mask_bin = cv2.warpAffine(mask_bin, M, (self.img_size, self.img_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask_bin.astype(np.float32)).unsqueeze(0)
        return img_t, mask_t
