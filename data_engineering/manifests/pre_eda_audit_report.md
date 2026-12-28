# Master X-Ray Data Engineering & Pre-EDA Audit Report

- **Generated (UTC)**: `2026-12-28T17:09:15.301592Z`
- **Registered Datasets**: **14 repositories** across Groups A, B, C, D
- **Total Expected Scale**: **469,004 images** (~**271.91 GB** raw)
- **Local C: Free Disk Space**: **1.79 GB** (Guardrail active — raw multi-GB downloads routed to Colab/Kaggle/External Drive)

---

## 1. Live Metadata Scraping Audit (All 14 Public Repositories)

| Group | Dataset ID | Provider | Live Status | Reported / Est. Size | Auth | Patient ID | AP/PA Meta | Masks/BBox |
|:---:|---|---|:---:|---:|:---:|:---:|:---:|:---:|
| **A** | `tb_qatar_dhaka` | kaggle | `LIVE_VERIFIED` | 695602161 bytes | Token/Login | No | No | - |
| **A** | `pulmonary_montgomery_shenzhen` | kaggle | `LIVE_VERIFIED` | 4387203169 bytes | Token/Login | Yes | Yes | - |
| **A** | `guangzhou_pneumonia` | mendeley | `LIVE_VERIFIED` | 6.55 GB | Public API | Yes | No | - |
| **A** | `covid19_radiography` | kaggle | `LIVE_VERIFIED` | 816029038 bytes | Token/Login | No | No | Mask |
| **A** | `mendeley_tb_2024` | mendeley | `LIVE_VERIFIED` | See nested folders | Public API | No | No | - |
| **B** | `shenzhen_montgomery_masks` | kaggle | `LIVE_VERIFIED` | 10281955076 bytes | Token/Login | Yes | Yes | Mask |
| **B** | `v7labs_covid_segmentation` | github | `LIVE_VERIFIED` | 231.50 MB | Public API | Yes | Yes | Mask |
| **B** | `rsna_pneumonia_detection` | kaggle_competition | `LIVE_VERIFIED` | ~3.7 GB | Token/Login | Yes | Yes | BBox |
| **C** | `nih_chestxray14` | kaggle | `LIVE_VERIFIED` | 45096150231 bytes | Token/Login | Yes | Yes | BBox |
| **C** | `chexpert_small` | kaggle | `LIVE_VERIFIED` | 11496130509 bytes | Token/Login | Yes | Yes | - |
| **C** | `vindr_cxr` | physionet | `LIVE_VERIFIED` | ~190.0 GB | Token/Login | Yes | Yes | BBox |
| **D** | `mura_stanford` | stanford | `LIVE_VERIFIED` | ~3.3 GB | Token/Login | Yes | No | - |
| **D** | `fracatlas` | figshare | `LIVE_VERIFIED` | 322.76 MB | Public API | No | Yes | Mask/BBox |
| **D** | `mendeley_bone_fracture` | mendeley | `LIVE_VERIFIED` | 1.96 GB | Public API | No | No | - |

## 2. Storage Planning by Group (Guardrail Margin 1.35x)

| Group | Description | Datasets | Est. Raw Size (GB) | Recommended Free Space (GB) | Local C: Ready? |
|:---:|---|:---:|---:|---:|:---:|
| **A** | Multi-Disease Lung & TB | 5 | 6.77 GB | 9.14 GB | NO (Use Colab/Kaggle/External) |
| **B** | Lung Segmentation & Localization | 3 | 13.53 GB | 18.27 GB | NO (Use Colab/Kaggle/External) |
| **C** | Large-Scale Multi-Label (14+ Thoracic) | 3 | 246.00 GB | 332.10 GB | NO (Use Colab/Kaggle/External) |
| **D** | Orthopedic / Non-Thoracic Bone X-Ray | 3 | 5.61 GB | 7.57 GB | NO (Use Colab/Kaggle/External) |

## 3. Cross-Source Data Leakage & Overlap Risk Matrix

| Source A | Source B | Risk | Root Cause | Mandatory Engineering Mitigation |
|---|---|:---:|---|---|
| `tb_qatar_dhaka` | `pulmonary_montgomery_shenzhen` | **CRITICAL** | Direct image reuse of NLM Montgomery (138) & Shenzhen (662) scans. | Deduplicate by pHash (Hamming <= 6) & stem matching before train/val/test split. |
| `pulmonary_montgomery_shenzhen` | `shenzhen_montgomery_masks` | **CRITICAL** | Same underlying X-ray images (with vs without binary lung masks). | Join as 1:1 image+mask pairs rather than treating as independent samples. |
| `tb_qatar_dhaka` | `covid19_radiography` | **HIGH** | Both pull Normal scans from RSNA Pneumonia Challenge (~3,000+ overlapping Normals). | pHash + dHash deduplication cluster grouping; keep one canonical copy per cluster. |
| `guangzhou_pneumonia` | `covid19_radiography` | **CRITICAL** | Viral Pneumonia class in COVID-19 Radiography is sourced directly from Guangzhou Pneumonia. | Deduplicate via pHash and flag pediatric vs adult age domain mismatch. |
| `rsna_pneumonia_detection` | `nih_chestxray14` | **CRITICAL** | RSNA Pneumonia is an annotated DICOM subset derived directly from NIH ChestX-ray14. | Never place matching RSNA & NIH images across train/test boundaries; deduplicate via pHash. |
| `v7labs_covid_segmentation` | `covid19_radiography` | **MEDIUM** | Both aggregate open COVID-19 X-ray repositories (e.g., ieee8023 / Cohen collection). | Run pHash clustering across all thoracic datasets before finalizing splits. |

## 4. Baseline Workspace Dataset Audit (`outputs/metadata_clean.csv`)

Total baseline rows audited: **7,208**

| Source / Sub-Source | Count | Labels | Formats | Median Resolution | Blur (<50) |
|---|---:|---|---|---|---:|
| `kaggle/belarus` | 306 | TB:306 | png:306 | 512x512 | 278 (90.85%) |
| `kaggle/nlm` | 800 | Normal:406, TB:394 | png:800 | 512x512 | 387 (48.38%) |
| `kaggle/rsna` | 3,094 | Normal:3094 | png:3094 | 512x512 | 295 (9.53%) |
| `mendeley/mendeley_single` | 3,008 | Normal:514, TB:2494 | jpg:3008 | 256x256 | 320 (10.64%) |

## 5. Live Local Holdout Audit (`Testing/` — 6 Images)

- **Unique Perceptual Clusters**: 5 / 6 (Duplicates flagged: 1)

| Filename | Format | Resolution | Laplacian Var | Blur? | Border Marker Risk | pHash (64-bit) | dHash (64-bit) |
|---|---:|---|---:|:---:|---:|---|---|
| `tubercolosis (1).jpg` | jpg | 630x630 | 34.6 | Yes | 0.00 | `193bc41b1ec21e1f` | `f09733333371d0f0` |
| `tubercolosis (1).webp` | webp | 480x480 | 60.5 | No | 0.00 | `193bc41b1ec21e1f` | `f09733333371d0f0` |
| `tubercolosis (2).webp` | webp | 850x905 | 22.8 | Yes | 0.00 | `4dbf131a941e1e4c` | `33123736333371d0` |
| `tubercolosis (4).jpg` | jpg | 1172x822 | 62.7 | No | 0.00 | `5c72d653421b471b` | `f036333333337070` |
| `tubercolosis (5).jpg` | jpg | 762x901 | 766.5 | No | 0.94 | `1d7c465313431e9b` | `f03333333372f0f0` |
| `tubercolosis (6).jpg` | jpg | 202x233 | 270.4 | No | 0.64 | `1eedf242831d0d1e` | `7333333371717171` |

## 6. Automated Pipeline Self-Verification Tests

| Verification Test | Result | Key Evidence |
|---|:---:|---|
| `test_phash_cross_source_dedup` | **PASS** | `phash_hamming_png512_vs_jpg256=2, primary_selected=kaggle_512.png` |
| `test_zero_leakage_patient_split` | **PASS** | `split_counts={'train': 47, 'val': 12, 'dup_drop': 1}, patients_leaked=0` |
| `test_corner_marker_detector` | **PASS** | `clean_score=0.0, marked_L_score=0.7844` |
| `test_patient_projection_parser` | **PASS** | `parsed_samples=[('guangzhou_pneumonia_person100', 'Unknown'), ('chexpert_small_patient00042', 'Lateral'), ('nlm_MCUCXR_0015', 'PA')]` |
| `test_storage_guardrail` | **PASS** | `free_gb=1.79, required_all_groups_gb=367.08, blocked_safely=True` |
