# Two-Stage Lung-Guided Multi-Class Respiratory Triage (`modeling/`)

Pipeline modeling yang dirancang khusus berdasarkan temuan audit EDA pada 78.968 aset mentah (**Cramér's V = 0.6409**, **22.849 lung masks**, **24.135 citra X-ray bersih**, **0 kebocoran pasien/duplikat**):

## Arsitektur 2 Tahap

1. **Stage 1 — Lung Segmentation & Anatomical ROI Extractor** (`unet_lung.py` + `03_stage1_lung_segmentation_unet.ipynb`)
   - Arsitektur: **Residual Attention U-Net** (~7.8M parameter, PyTorch AMP fp16, `BCE + Soft Dice Loss`).
   - Dilatih menggunakan **22.849 pasangan lung masks** (`covid19_radiography` + `shenzhen_montgomery_masks`).
   - Output: `stage1_lung_unet_best.pt` + cache bounding box paru-paru **`lung_roi_boxes.csv`** untuk seluruh 24.135 citra klasifikasi (menghilangkan bias teks sudut `"L"/"R"/"PORTABLE"` dan bingkai tubuh).

2. **Stage 2 — Multi-Class Respiratory Triage** (`triage_models.py` + `04_stage2_multiclass_respiratory_triage.ipynb`)
   - Kelas klinis (4 kelas): **`Normal`**, **`Tuberculosis`**, **`Pneumonia`** (Bacterial + Viral), **`COVID-19`**.
   - Arsitektur pembanding: **DenseNet121 (CheXNet backbone)** vs **ConvNeXt-Tiny**.
   - **Anti-Clever-Hans Engineering**:
     - Stage-1 Lung ROI crop + resize `INTER_AREA` **sebelum** CLAHE (`2.0`, `8×8`).
     - Simulasi kompresi JPEG (`q=50..95`) & *downscale-upscale jitter* saat training agar perbedaan PNG vs JPG tidak bisa dijadikan *shortcut*.
     - **2D Domain-Balanced `WeightedRandomSampler`** (`triage_label × dataset_id`, α=0.75).
     - Wajib evaluasi **per `dataset_id`**, kalibrasi threshold TB (**Recall ≥ 0.95**), uji holdout `Testing/`, dan audit visual **Multi-Class Grad-CAM**.
