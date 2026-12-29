"""
Local CPU Verification Suite for `modeling/` package (runs cleanly even without PyTorch installed).

Verifies:
  1. Anti-Clever-Hans preprocessing pipeline on real holdout X-rays in `Testing/`.
  2. Anatomical Lung ROI extraction (`extract_lung_roi_box`) including connected-component noise removal & fallback.
  3. Domain-invariance augmentation (`apply_domain_invariance_aug`: JPEG + resolution jitter + affine).
  4. Python AST syntax integrity of all PyTorch modules (`unet_lung.py`, `triage_models.py`) and
     both Colab GPU notebooks (`03_stage1_lung_segmentation_unet.ipynb`, `04_stage2_multiclass_respiratory_triage.ipynb`).
"""

from __future__ import annotations
import ast
import json
from pathlib import Path

import numpy as np

from .preprocessing import (
    apply_domain_invariance_aug,
    apply_neutral_lung_mask_and_crop,
    apply_pixel_lung_mask_and_crop,
    build_soft_lung_mask,
    crop_by_relative_box,
    extract_lung_roi_box,
    load_xray_grayscale,
    preprocess_premasked_lung_for_triage,
    preprocess_v22_neutral_lung_pair,
    preprocess_xray_for_triage,
)


def run_all_checks() -> None:
    print("=" * 70)
    print("MODELING PIPELINE LOCAL VERIFICATION SUITE")
    print("=" * 70)

    # 1. Test Lung ROI box extraction with noisy corner speck
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[50:200, 45:115] = 0.95   # Left lung
    mask[50:200, 140:210] = 0.95  # Right lung
    mask[5:12, 5:12] = 0.99       # Corner noise speck (must be suppressed!)
    roi = extract_lung_roi_box(mask, threshold=0.5, margin_ratio=0.10)
    assert roi[0] > 0.08 and roi[1] > 0.10 and roi[2] < 0.92 and roi[3] < 0.90, f"Unexpected ROI: {roi}"
    print(f"[PASS] 1. Lung ROI extraction suppressed corner noise -> {roi}")

    # 2. Test empty mask safety fallback
    fallback_roi = extract_lung_roi_box(np.zeros((256, 256), dtype=np.float32))
    assert fallback_roi == (0.06, 0.06, 0.94, 0.94), f"Fallback mismatch: {fallback_roi}"
    print(f"[PASS] 2. Empty mask safety fallback -> {fallback_roi}")

    # 2b. Test v2.1 Pixel-Level Soft Lung Masking (hole fill + zero out corner text markers!)
    import cv2
    mask_with_hole = mask.copy()
    mask_with_hole[95:125, 65:95] = 0.0  # Simulate dense white TB consolidation hole inside left lung
    soft_m, tight_box = build_soft_lung_mask(mask_with_hole, threshold=0.45, dilate_px=10, feather_sigma=5.0)
    assert soft_m is not None and soft_m[110, 80] >= 0.99, "Internal TB consolidation hole was NOT filled!"
    synth_xray = np.full((256, 256), 140, dtype=np.uint8)
    cv2.putText(synth_xray, "L", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    masked_u8, mask_u8, used_unet = apply_pixel_lung_mask_and_crop(synth_xray, mask_with_hole, img_size=256)
    assert used_unet is True and masked_u8.shape == (256, 256)
    assert int(masked_u8[0, 0]) == 0 and int(masked_u8[0, 255]) == 0, "Corner pixels were NOT zeroed out!"
    t_masked = preprocess_premasked_lung_for_triage(masked_u8, img_size=256, augment=True, rng=np.random.default_rng(7))
    assert t_masked.shape == (3, 256, 256) and np.isfinite(t_masked).all()
    print(f"[PASS] 2b. v2.1 Pixel-Level Soft Lung Masking filled internal hole & zeroed corners -> box={tight_box}")

    # 2c. Test v2.2 Neutral Lung-Mean Fill & Joint Image+Mask Augmentation (320x320)
    neutral_u8, n_mask_u8, used_n = apply_neutral_lung_mask_and_crop(synth_xray, mask_with_hole, img_size=320)
    assert used_n is True and neutral_u8.shape == (320, 320) and n_mask_u8.shape == (320, 320)
    # Corner must match neutral lung fill (NOT pitch-black 0 and NOT white 'L' text 255!)
    assert 40 < int(neutral_u8[0, 0]) < 220 and int(neutral_u8[0, 0]) == int(neutral_u8[0, 319]), "Neutral fill mismatch!"
    x_v22, m_v22 = preprocess_v22_neutral_lung_pair(neutral_u8, n_mask_u8, img_size=320, augment=True, rng=np.random.default_rng(9))
    assert x_v22.shape == (3, 320, 320) and m_v22.shape == (1, 320, 320)
    assert float(m_v22.min()) >= 0.0 and float(m_v22.max()) <= 1.0 and np.isfinite(x_v22).all()
    print(f"[PASS] 2c. v2.2 Neutral Lung-Mean Fill (fill={int(neutral_u8[0,0])}) & joint 320px image+mask aug verified")

    # 3. Test preprocessing + JPEG/res augmentation on real Testing/ X-rays
    testing_dir = Path("Testing")
    imgs = sorted(p for p in testing_dir.iterdir() if p.is_file()) if testing_dir.exists() else []
    assert len(imgs) > 0, "No sample images in Testing/"
    rng = np.random.default_rng(42)
    for p in imgs:
        g = load_xray_grayscale(p)
        t_eval = preprocess_xray_for_triage(g, img_size=256, roi_box=roi, augment=False)
        t_aug = preprocess_xray_for_triage(g, img_size=256, roi_box=roi, augment=True, rng=rng)
        assert t_eval.shape == (3, 256, 256) and t_eval.dtype == np.float32
        assert t_aug.shape == (3, 256, 256) and np.isfinite(t_aug).all()
    print(f"[PASS] 3. Anti-Clever-Hans preprocessing & JPEG/res aug verified on {len(imgs)} real X-rays")

    # 4. AST syntax check on PyTorch modules
    for mod_path in [Path("modeling/unet_lung.py"), Path("modeling/triage_models.py")]:
        ast.parse(mod_path.read_text(encoding="utf-8"))
        print(f"[PASS] 4. AST syntax verified -> {mod_path}")

    # 5. AST syntax check on both Colab GPU notebooks
    for nb_path in [
        Path("modeling/03_stage1_lung_segmentation_unet.ipynb"),
        Path("modeling/04_stage2_multiclass_respiratory_triage.ipynb"),
    ]:
        if nb_path.exists():
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            for idx, c in enumerate(code_cells, 1):
                src = "".join(c["source"])
                # Replace Colab shell magics (`!...`) with indentation-preserving `pass` before AST parse
                cleaned = "\n".join(
                    (line[: len(line) - len(line.lstrip())] + "pass") if line.lstrip().startswith("!") else line
                    for line in src.splitlines()
                )
                ast.parse(cleaned)
            print(f"[PASS] 5. Notebook JSON & AST verified ({len(code_cells)} code cells) -> {nb_path}")

    print("\nALL MODELING VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_all_checks()
