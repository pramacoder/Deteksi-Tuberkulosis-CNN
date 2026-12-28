"""
End-to-End Verification & Pre-EDA Audit Report Generator.

1. Audits live scraped metadata manifests (all 14 repositories across Groups A-D).
2. Audits existing workspace baseline (`outputs/metadata_clean.csv` + `Testing/` images).
3. Runs automated verification tests for:
   - Perceptual hash (pHash/dHash) cross-source duplicate detection under resize + JPEG compression
   - Zero patient-leakage & zero duplicate-leakage connected-component splitting
   - Burned-in radiographic corner-marker ("L"/"R"/"PORTABLE") risk scoring
   - Pre-flight disk-space storage guardrail
4. Generates `data_engineering/manifests/pre_eda_audit_report.md`.
"""

from __future__ import annotations
import csv
import datetime as dt
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from .registry import MASTER_REGISTRY, OVERLAP_MATRIX, get_datasets_by_group
from .downloader import check_disk_guardrail
from .audit_pipeline import (
    assign_leakage_free_splits,
    audit_existing_legacy_metadata,
    cluster_duplicates,
    compute_border_text_risk,
    compute_dhash_64,
    compute_phash_64,
    hamming_distance_hex,
    parse_patient_and_projection,
    save_master_index_csv,
    scan_image_directory,
    summarize_records,
)


def run_engineering_self_tests() -> Dict[str, Any]:
    """Run deterministic self-tests proving every anti-leakage & audit invariant works."""
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # --- Test 1: Cross-source pHash/dHash deduplication across resize & JPEG compression ---
        rng = np.random.default_rng(123)
        yy, xx = np.mgrid[0:512, 0:512]
        # Synthetic chest-like structured phantom (two dark lung ovals + bright mediastinum)
        phantom = np.full((512, 512), 185, dtype=np.float32)
        left_lung = ((xx - 165) / 85.0) ** 2 + ((yy - 255) / 145.0) ** 2 <= 1.0
        right_lung = ((xx - 347) / 85.0) ** 2 + ((yy - 255) / 145.0) ** 2 <= 1.0
        phantom[left_lung | right_lung] = 55.0
        phantom += rng.normal(0, 4.0, size=(512, 512)).astype(np.float32)
        phantom_u8 = np.clip(phantom, 0, 255).astype(np.uint8)

        # Copy A: 512x512 lossless PNG (Kaggle style)
        p_png = tmp / "kaggle_512.png"
        cv2.imwrite(str(p_png), phantom_u8)

        # Copy B: 256x256 JPEG q=75 (Mendeley / recompressed style)
        p_jpg = tmp / "mendeley_256.jpg"
        cv2.imwrite(str(p_jpg), cv2.resize(phantom_u8, (256, 256), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 75])

        # Distinct image C: shifted & different anatomy (should NOT match)
        phantom2 = np.full((512, 512), 160, dtype=np.uint8)
        cv2.circle(phantom2, (256, 256), 120, 40, -1)
        cv2.rectangle(phantom2, (100, 350), (412, 460), 230, -1)
        p_diff = tmp / "distinct_512.png"
        cv2.imwrite(str(p_diff), phantom2)

        recs = [
            *scan_image_directory(tmp, dataset_id="tb_qatar_dhaka", group="A", source="kaggle", default_label="Tuberculosis")
        ]
        # Re-tag dataset_id to simulate cross-source collision
        for r in recs:
            if r["original_filename"] == "mendeley_256.jpg":
                r["dataset_id"] = "mendeley_tb_2024"
                r["source"] = "mendeley"
        dup_stats = cluster_duplicates(recs, phash_max_dist=6, dhash_max_dist=6)
        by_name = {r["original_filename"]: r for r in recs}

        same_cluster = by_name["kaggle_512.png"]["duplicate_cluster_id"] == by_name["mendeley_256.jpg"]["duplicate_cluster_id"]
        diff_cluster = by_name["kaggle_512.png"]["duplicate_cluster_id"] != by_name["distinct_512.png"]["duplicate_cluster_id"]
        primary_is_png = by_name["kaggle_512.png"]["is_primary_copy"] is True and by_name["mendeley_256.jpg"]["is_primary_copy"] is False
        p_dist = hamming_distance_hex(by_name["kaggle_512.png"]["phash_64"], by_name["mendeley_256.jpg"]["phash_64"])
        results["test_phash_cross_source_dedup"] = {
            "passed": bool(same_cluster and diff_cluster and primary_is_png and dup_stats["cross_source_duplicate_clusters"] == 1),
            "phash_hamming_png512_vs_jpg256": p_dist,
            "primary_selected": "kaggle_512.png" if primary_is_png else "FAILED",
        }

        # --- Test 2: Zero Patient-Leakage & Zero Duplicate-Leakage Splitting ---
        synth_records = []
        for pid in range(1, 21):
            for view_idx in range(3):
                synth_records.append({
                    "image_uid": f"S_{pid}_{view_idx}",
                    "dataset_id": "nih_chestxray14" if pid <= 10 else "guangzhou_pneumonia",
                    "canonical_label": "Tuberculosis" if pid % 2 == 0 else "Normal",
                    "patient_id": f"pat_{pid:03d}",
                    "duplicate_cluster_id": f"CLU_{pid:03d}_{view_idx}",
                    "is_primary_copy": True,
                    "is_corrupt": False,
                })
        # Add an intentional cross-patient duplicate link between pat_001 and pat_002
        synth_records[0]["duplicate_cluster_id"] = "CLU_SHARED"
        synth_records[3]["duplicate_cluster_id"] = "CLU_SHARED"
        synth_records[3]["is_primary_copy"] = False

        split_counts = assign_leakage_free_splits(synth_records, 0.70, 0.15, 0.15, seed=42)
        pat_splits: Dict[str, set] = {}
        for r in synth_records:
            base_split = r["recommended_split"].replace("dup_drop_", "")
            pat_splits.setdefault(r["patient_id"], set()).add(base_split)
        zero_patient_leak = all(len(s) == 1 for s in pat_splits.values())
        shared_linked = (
            synth_records[0]["recommended_split"].replace("dup_drop_", "")
            == synth_records[3]["recommended_split"].replace("dup_drop_", "")
        )
        results["test_zero_leakage_patient_split"] = {
            "passed": bool(zero_patient_leak and shared_linked),
            "split_counts": split_counts,
            "patients_leaked": sum(1 for s in pat_splits.values() if len(s) > 1),
        }

        # --- Test 3: Corner Text Marker ("PORTABLE" / "L") Risk Detector ---
        clean_img = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(clean_img, (128, 128), 70, 120, -1)
        marked_img = clean_img.copy()
        cv2.putText(marked_img, "L", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        score_clean = compute_border_text_risk(clean_img)
        score_marked = compute_border_text_risk(marked_img)
        results["test_corner_marker_detector"] = {
            "passed": bool(score_marked > 0.5 and score_clean < 0.1),
            "clean_score": score_clean,
            "marked_L_score": score_marked,
        }

        # --- Test 4: Patient-ID & Projection Parser ---
        p1, v1 = parse_patient_and_projection("guangzhou_pneumonia", "train/PNEUMONIA/person100_bacteria_475.jpeg")
        p2, v2 = parse_patient_and_projection("chexpert_small", "CheXpert/train/patient00042/study1/view2_lateral.jpg")
        p3, v3 = parse_patient_and_projection("pulmonary_montgomery_shenzhen", "CXR_png/MCUCXR_0015_0.png")
        results["test_patient_projection_parser"] = {
            "passed": (p1 == "guangzhou_pneumonia_person100" and p2 == "chexpert_small_patient00042" and v2 == "Lateral" and p3 == "nlm_MCUCXR_0015" and v3 == "PA"),
            "parsed_samples": [(p1, v1), (p2, v2), (p3, v3)],
        }

        # --- Test 5: Pre-flight Storage Guardrail ---
        guard_all = check_disk_guardrail(get_datasets_by_group(["A", "B", "C", "D"]), ".")
        results["test_storage_guardrail"] = {
            "passed": bool(guard_all["required_with_margin_gb"] > 200.0 and guard_all["free_gb"] >= 0.0),
            "free_gb": guard_all["free_gb"],
            "required_all_groups_gb": guard_all["required_with_margin_gb"],
            "blocked_safely": not guard_all["sufficient_space"],
        }

    return results


def generate_pre_eda_report(
    manifests_dir: str | Path = "data_engineering/manifests",
    testing_dir: str | Path = "Testing",
    legacy_csv: str | Path = "outputs/metadata_clean.csv",
) -> Path:
    mdir = Path(manifests_dir)
    mdir.mkdir(parents=True, exist_ok=True)

    # 1. Load live scraped registry
    live_json_path = mdir / "master_registry_live.json"
    live_data = json.loads(live_json_path.read_text(encoding="utf-8")) if live_json_path.exists() else {}

    # 2. Scan local Testing/ directory with full audit pipeline
    testing_records = scan_image_directory(
        root_dir=testing_dir,
        dataset_id="local_testing_holdout",
        group="A",
        source="local_testing",
        sub_source="user_holdout",
        anatomical_domain="thoracic",
        default_label="Tuberculosis",
    )
    testing_dup = cluster_duplicates(testing_records)
    testing_splits = assign_leakage_free_splits(testing_records)
    testing_summary = summarize_records(testing_records)
    save_master_index_csv(testing_records, mdir / "local_testing_audited_index.csv")

    # 3. Audit legacy workspace metadata_clean.csv
    legacy_audit = audit_existing_legacy_metadata(legacy_csv)

    # 4. Run engineering self-tests
    self_tests = run_engineering_self_tests()

    # 5. Storage audit per group
    storage_by_group = {
        g: check_disk_guardrail(get_datasets_by_group([g]), ".")
        for g in ("A", "B", "C", "D")
    }
    storage_all = check_disk_guardrail(get_datasets_by_group(["A", "B", "C", "D"]), ".")

    # Build Markdown Report
    lines: List[str] = [
        "# Master X-Ray Data Engineering & Pre-EDA Audit Report",
        "",
        f"- **Generated (UTC)**: `{dt.datetime.utcnow().isoformat()}Z`",
        f"- **Registered Datasets**: **{len(MASTER_REGISTRY)} repositories** across Groups A, B, C, D",
        f"- **Total Expected Scale**: **{live_data.get('total_expected_images', 0):,} images** (~**{live_data.get('total_estimated_size_gb', 0):.2f} GB** raw)",
        f"- **Local C: Free Disk Space**: **{storage_all['free_gb']:.2f} GB** (Guardrail active — raw multi-GB downloads routed to Colab/Kaggle/External Drive)",
        "",
        "---",
        "",
        "## 1. Live Metadata Scraping Audit (All 14 Public Repositories)",
        "",
        "| Group | Dataset ID | Provider | Live Status | Reported / Est. Size | Auth | Patient ID | AP/PA Meta | Masks/BBox |",
        "|:---:|---|---|:---:|---:|:---:|:---:|:---:|:---:|",
    ]

    for ds in live_data.get("datasets", []):
        ep0 = ds["sources"][0]
        live0 = ds["live_scrape"][0] if ds.get("live_scrape") else {}
        status = live0.get("status", "UNKNOWN")
        size_str = live0.get("total_size_human") or live0.get("content_size_reported") or f"~{ds['est_size_gb']} GB"
        auth = "Token/Login" if ep0["auth_required"] else "Public API"
        mb = "/".join(x for x, flag in [("Mask", ds["has_masks"]), ("BBox", ds["has_bboxes"])] if flag) or "-"
        lines.append(
            f"| **{ds['group']}** | `{ds['dataset_id']}` | {ep0['provider']} | `{status}` | {size_str} | {auth} | "
            f"{'Yes' if ds['has_patient_id'] else 'No'} | {'Yes' if ds['has_projection_meta'] else 'No'} | {mb} |"
        )

    lines.extend([
        "",
        "## 2. Storage Planning by Group (Guardrail Margin 1.35x)",
        "",
        "| Group | Description | Datasets | Est. Raw Size (GB) | Recommended Free Space (GB) | Local C: Ready? |",
        "|:---:|---|:---:|---:|---:|:---:|",
    ])
    group_names = {
        "A": "Multi-Disease Lung & TB",
        "B": "Lung Segmentation & Localization",
        "C": "Large-Scale Multi-Label (14+ Thoracic)",
        "D": "Orthopedic / Non-Thoracic Bone X-Ray",
    }
    for g in ("A", "B", "C", "D"):
        st = storage_by_group[g]
        cnt = len(get_datasets_by_group([g]))
        ready = "YES" if st["sufficient_space"] else "NO (Use Colab/Kaggle/External)"
        lines.append(
            f"| **{g}** | {group_names[g]} | {cnt} | {st['estimated_raw_gb']:.2f} GB | {st['required_with_margin_gb']:.2f} GB | {ready} |"
        )

    lines.extend([
        "",
        "## 3. Cross-Source Data Leakage & Overlap Risk Matrix",
        "",
        "| Source A | Source B | Risk | Root Cause | Mandatory Engineering Mitigation |",
        "|---|---|:---:|---|---|",
    ])
    for ov in OVERLAP_MATRIX:
        lines.append(
            f"| `{ov['source_a']}` | `{ov['source_b']}` | **{ov['risk']}** | {ov['reason']} | {ov['mitigation']} |"
        )

    if legacy_audit:
        lines.extend([
            "",
            "## 4. Baseline Workspace Dataset Audit (`outputs/metadata_clean.csv`)",
            "",
            f"Total baseline rows audited: **{legacy_audit['total_rows']:,}**",
            "",
            "| Source / Sub-Source | Count | Labels | Formats | Median Resolution | Blur (<50) |",
            "|---|---:|---|---|---|---:|",
        ])
        for k, v in legacy_audit["sub_source_breakdown"].items():
            lbls = ", ".join(f"{lk}:{lv}" for lk, lv in v["labels"].items())
            fmts = ", ".join(f"{fk}:{fv}" for fk, fv in v["formats"].items())
            lines.append(f"| `{k}` | {v['count']:,} | {lbls} | {fmts} | {v['median_resolution']} | {v['blur_count']} ({v['blur_pct']}%) |")

    lines.extend([
        "",
        "## 5. Live Local Holdout Audit (`Testing/` — 6 Images)",
        "",
        f"- **Unique Perceptual Clusters**: {testing_dup.get('unique_clusters', 0)} / {testing_dup.get('total_records', 0)} (Duplicates flagged: {testing_dup.get('duplicate_images_flagged', 0)})",
        "",
        "| Filename | Format | Resolution | Laplacian Var | Blur? | Border Marker Risk | pHash (64-bit) | dHash (64-bit) |",
        "|---|---:|---|---:|:---:|---:|---|---|",
    ])
    for r in testing_records:
        lines.append(
            f"| `{r['original_filename']}` | {r['file_format']} | {r['width']}x{r['height']} | {r['laplacian_var']:.1f} | "
            f"{'Yes' if r['is_blur'] else 'No'} | {r['border_text_risk_score']:.2f} | `{r['phash_64']}` | `{r['dhash_64']}` |"
        )

    lines.extend([
        "",
        "## 6. Automated Pipeline Self-Verification Tests",
        "",
        "| Verification Test | Result | Key Evidence |",
        "|---|:---:|---|",
    ])
    for tname, tval in self_tests.items():
        status = "PASS" if tval.get("passed") else "FAIL"
        evidence = ", ".join(f"{k}={v}" for k, v in tval.items() if k != "passed")
        lines.append(f"| `{tname}` | **{status}** | `{evidence}` |")

    report_path = mdir / "pre_eda_audit_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Save machine-readable audit JSON
    audit_json_path = mdir / "verification_results.json"
    audit_json_path.write_text(
        json.dumps(
            {
                "self_tests": self_tests,
                "testing_summary": testing_summary,
                "testing_dedup": testing_dup,
                "legacy_audit": legacy_audit,
                "storage_by_group": storage_by_group,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Pre-EDA Audit Report saved to: {report_path.resolve()}")
    all_passed = all(v.get("passed") for v in self_tests.values())
    print(f"Self-Verification Suite: {'ALL PASSED' if all_passed else 'SOME FAILED'} ({sum(1 for v in self_tests.values() if v.get('passed'))}/{len(self_tests)})")
    return report_path


if __name__ == "__main__":
    generate_pre_eda_report()
