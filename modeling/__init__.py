"""
Two-Stage Lung-Guided Multi-Class Respiratory Triage Modeling Package.

Architecture chosen directly from Pre-EDA & Audit findings:
  - Cramér's V = 0.6409 (High cross-source domain confounding)
  - 22,849 paired lung masks available for Stage 1 Lung Segmentation
  - 24,135 deduplicated unique X-rays (0 patient/cluster leakage)

Stages:
  1. Stage 1 (`unet_lung.py`): Residual Attention U-Net lung segmentation + anatomical ROI crop.
  2. Stage 2 (`triage_models.py`): DenseNet121 (CheXNet backbone) & ConvNeXt-Tiny multi-class
     respiratory triage with anti-Clever-Hans resolution/JPEG-invariant augmentation,
     2D domain-balanced sampling, per-source evaluation, and Multi-Class Grad-CAM.
"""
