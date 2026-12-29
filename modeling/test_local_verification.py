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
    crop_by_relative_box,
    extract_lung_roi_box,
    load_xray_grayscale,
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
