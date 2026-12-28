# Master X-Ray Data Engineering & Pre-EDA Audit Suite (Groups A–D)

Unified Data Engineering pipeline to scrape live metadata, safely download public & authenticated X-Ray repositories, deduplicate across sources via perceptual hashing, enforce leakage-free patient-level 2D stratified splits, and generate EDA-ready datasets across all 4 project domains:

| Group | Domain & Focus | Registered Datasets |
|:---:|---|---|
| **A** | Multi-Disease Lung & TB (Normal, TB, Pneumonia, COVID-19) | `tb_qatar_dhaka`, `pulmonary_montgomery_shenzhen`, `guangzhou_pneumonia`, `covid19_radiography`, `mendeley_tb_2024` |
| **B** | Lung Segmentation & Lesion Localization (Masks & BBoxes) | `shenzhen_montgomery_masks`, `v7labs_covid_segmentation`, `rsna_pneumonia_detection` |
| **C** | Large-Scale Multi-Label Thoracic (14+ Pathologies) | `nih_chestxray14`, `chexpert_small`, `vindr_cxr` |
| **D** | Orthopedic / Non-Thoracic Bone Fracture X-Ray | `mura_stanford`, `fracatlas`, `mendeley_bone_fracture` |

---

## Architecture Overview

- `registry.py` — Master catalog of all 14 repositories, exact API endpoints, canonical label schemas, and the **Cross-Source Overlap Risk Matrix**.
- `scraper.py` — Zero-bloat live metadata & file-manifest scraper (Mendeley Data Public API, Figshare REST API v2, GitHub API, Kaggle JSON-LD, PhysioNet, NIH Box, Stanford ML Group).
- `downloader.py` — Storage-safe multi-source downloader with **1.35× pre-flight disk guardrail**, MD5/SHA-256 verification, and KaggleHub/PhysioNet auth handling.
- `audit_pipeline.py` — Unified canonical schema builder (`master_index_audited.csv`) implementing:
  - Pure NumPy + OpenCV **MD5 + 64-bit dHash + 64-bit pHash** cross-source deduplication (resilient to resize & JPEG recompression).
  - **Union-Find Connected-Component Splitting** uniting both `duplicate_cluster_id` and `patient_id` with **2D Stratification (`canonical_label × dataset_id`)**.
  - Per-source blur audit (`laplacian_var`), resolution/format profiling, projection (`AP`/`PA`/`Lateral`) parsing, and corner text-marker (`"L"`, `"R"`, `"PORTABLE"`) risk scoring.
- `verify_and_report.py` — Automated self-verification suite & Pre-EDA Audit Report generator (`manifests/pre_eda_audit_report.md`).
- `01_master_data_engineering_and_audit.ipynb` — Ready-to-run Google Colab / Kaggle / Local notebook.

---

## Quick Start (CLI)

```bash
# 1. Scrape live metadata & direct file manifests for all 14 datasets (safe on low disk)
python -m data_engineering.scraper --groups A B C D

# 2. Dry-run disk guardrail check before downloading
python -m data_engineering.downloader --groups A B D --output-dir D:/xray_lakehouse --dry-run

# 3. Download selected groups or individual datasets (auto-verifies MD5/SHA256)
python -m data_engineering.downloader --datasets fracatlas mendeley_tb_2024 --output-dir D:/xray_lakehouse/raw

# 4. Run full self-verification & generate Pre-EDA Audit Report
python -m data_engineering.verify_and_report
```

## Running in Google Colab / Kaggle

Open [`01_master_data_engineering_and_audit.ipynb`](01_master_data_engineering_and_audit.ipynb) directly in Google Colab or Kaggle to mount cloud storage, securely authenticate Kaggle API credentials, download selected groups (`A`, `B`, `C`, `D`), and export the clean `master_index_audited.csv` for the next EDA stage.
