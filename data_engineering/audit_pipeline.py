"""
Unified X-Ray Data Engineering & Pre-EDA Audit Engine.

Implements all mandatory audit pillars before merging public X-ray repositories:
  1. Unified Canonical Master Index Schema across Groups A, B, C, D.
  2. Pure NumPy/OpenCV Cross-Source Perceptual Deduplication (MD5 + 64-bit dHash + 64-bit pHash)
     to catch exact copies AND resized/recompressed duplicates across Kaggle/Mendeley/RSNA/NIH.
  3. Patient-ID & Projection-View (AP/PA/Lateral) Extraction + Corner Text-Artifact Risk Scoring
     ("L", "R", "PORTABLE" burned-in corner markers).
  4. Per-Source Image Quality Audit (corrupt images, resolution/format shifts, per-source blur).
  5. Leakage-Free Connected-Component Stratified Splitting:
     Unites duplicate clusters AND shared patient_ids via Union-Find, then stratifies
     2D by (canonical_label x dataset_id) across train / val / test.

Zero pandas dependency required (pure stdlib + numpy + cv2 + PIL) for maximum portability.
"""

from __future__ import annotations
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

MASTER_SCHEMA_COLUMNS = [
    "image_uid",
    "dataset_id",
    "group",
    "source",
    "sub_source",
    "anatomical_domain",
    "filepath",
    "original_filename",
    "patient_id",
    "projection_view",
    "canonical_label",
    "multi_label_json",
    "mask_path",
    "bbox_json",
    "width",
    "height",
    "aspect_ratio",
    "channels",
    "file_format",
    "file_size_bytes",
    "is_corrupt",
    "laplacian_var",
    "is_blur",
    "mean_intensity",
    "std_intensity",
    "border_text_risk_score",
    "md5_hash",
    "dhash_64",
    "phash_64",
    "duplicate_cluster_id",
    "is_primary_copy",
    "strat_key",
    "recommended_split",
]


# =============================================================================
# 1. Perceptual Hashing (Pure NumPy + OpenCV — No external imagehash required)
# =============================================================================

def compute_md5(filepath: str | Path) -> str:
    h = hashlib.md5()
    with open(filepath, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bits_to_hex(bits: np.ndarray) -> str:
    flat = bits.astype(np.uint8).ravel()
    val = 0
    for b in flat:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def compute_dhash_64(img_gray: np.ndarray) -> str:
    """64-bit Difference Hash (gradient hash), robust to resize & slight brightness shifts."""
    resized = cv2.resize(img_gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return _bits_to_hex(diff)


def compute_phash_64(img_gray: np.ndarray) -> str:
    """64-bit Perceptual DCT Hash, robust to resize, aspect changes & JPEG recompression."""
    resized = cv2.resize(img_gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].copy()
    # Exclude DC component [0, 0] when computing median so global brightness doesn't skew hash
    vals = low_freq.ravel()[1:]
    med = float(np.median(vals))
    bits = low_freq > med
    bits[0, 0] = False  # stabilize DC bit
    return _bits_to_hex(bits)


def hamming_distance_hex(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


# =============================================================================
# 2. Image Quality, Blur & Shortcut Corner-Artifact Auditing
# =============================================================================

def load_grayscale_safe(filepath: str | Path) -> Tuple[Optional[np.ndarray], int, str]:
    """Safely load grayscale image with OpenCV + PIL fallback (supports WebP & Unicode paths)."""
    p = Path(filepath)
    fmt = p.suffix.lower().lstrip(".")
    try:
        raw = p.read_bytes()
        arr = np.frombuffer(raw, np.uint8)
        img_color = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img_color is None:
            with Image.open(p) as pil_im:
                fmt = (pil_im.format or fmt).lower()
                arr_pil = np.array(pil_im)
                if arr_pil.ndim == 2:
                    return arr_pil, 1, fmt
                ch = arr_pil.shape[2]
                gray = cv2.cvtColor(arr_pil[:, :, :3], cv2.COLOR_RGB2GRAY)
                return gray, ch, fmt

        if img_color.ndim == 2:
            return img_color, 1, fmt
        ch = img_color.shape[2]
        gray = cv2.cvtColor(img_color[:, :, :3], cv2.COLOR_BGR2GRAY)
        return gray, ch, fmt
    except Exception:
        return None, 0, fmt


def compute_border_text_risk(img_gray: np.ndarray) -> float:
    """
    Estimate risk [0.0 .. 1.0] of burned-in radiographic text markers ("L", "R", "PORTABLE", "AP")
    or bright frame artifacts in the outer 12% corner zones.
    High local contrast + bright high-frequency pixels in corners indicates embedded annotation text.
    """
    h, w = img_gray.shape[:2]
    if h < 32 or w < 32:
        return 0.0
    std_img = cv2.resize(img_gray, (256, 256), interpolation=cv2.INTER_AREA)
    m = 32  # outer 12.5% corner patches (32x32)
    corners = [
        std_img[:m, :m],
        std_img[:m, -m:],
        std_img[-m:, :m],
        std_img[-m:, -m:],
    ]
    scores = []
    for c in corners:
        # Sharp white text on dark corner has high bright-tail fraction AND strong edges
        p95 = float(np.percentile(c, 95))
        p20 = float(np.percentile(c, 20))
        contrast = (p95 - p20) / 255.0
        edges = cv2.Canny(c, 80, 180)
        edge_density = float(np.mean(edges > 0))
        bright_sparse = float(np.mean(c > 210))
        # Sweet spot for text marker: 0.5%..25% bright pixels + sharp edges + high contrast
        if 0.004 <= bright_sparse <= 0.30 and contrast > 0.45:
            scores.append(min(1.0, contrast * 0.6 + min(1.0, edge_density * 8.0) * 0.4))
        else:
            scores.append(0.0)
    return round(max(scores), 4)


# =============================================================================
# 3. Patient-ID & Projection-View Parser across Public X-Ray Conventions
# =============================================================================

def parse_patient_and_projection(dataset_id: str, filepath: str | Path) -> Tuple[str, str]:
    """
    Extract (patient_id, projection_view) from standard public dataset path conventions.
    Returns ("", "Unknown") when unavailable in path/filename alone.
    """
    p = Path(filepath)
    name = p.name
    norm_path = str(p).replace("\\", "/")

    patient_id = ""
    projection = "Unknown"

    # 1. Guangzhou Pneumonia: person100_bacteria_475.jpeg or IM-0115-0001.jpeg
    m_gz = re.match(r"^(person\d+)_", name, flags=re.IGNORECASE)
    if m_gz:
        patient_id = f"{dataset_id}_{m_gz.group(1).lower()}"
    else:
        m_im = re.match(r"^(IM-\d+)-", name, flags=re.IGNORECASE)
        if m_im:
            patient_id = f"{dataset_id}_{m_im.group(1).lower()}"

    # 2. Montgomery & Shenzhen: MCUCXR_0001_0.png / CHNCXR_0001_0.png
    m_nlm = re.match(r"^((?:MCU|CHN)CXR_\d+)_", name, flags=re.IGNORECASE)
    if m_nlm:
        patient_id = f"nlm_{m_nlm.group(1).upper()}"
        projection = "PA"

    # 3. NIH ChestX-ray14: 00000001_000.png
    m_nih = re.match(r"^(\d{8})_\d{3}\.", name)
    if m_nih:
        patient_id = f"nih_{m_nih.group(1)}"

    # 4. CheXpert / MURA: .../patient00001/study1/view1_frontal.jpg
    m_pat = re.search(r"/(patient\d+)/", norm_path, flags=re.IGNORECASE)
    if m_pat:
        patient_id = f"{dataset_id}_{m_pat.group(1).lower()}"

    # Projection cues from filename/path
    lower_path = norm_path.lower()
    if "lateral" in lower_path or "_lat" in lower_path:
        projection = "Lateral"
    elif "frontal" in lower_path:
        projection = "Frontal"
    elif re.search(r"[_-]ap[_.-]", lower_path):
        projection = "AP"
    elif re.search(r"[_-]pa[_.-]", lower_path):
        projection = "PA"

    return patient_id, projection


# =============================================================================
# 4. Union-Find Duplicate Clustering & Leakage-Free 2D Stratified Split
# =============================================================================

class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_duplicates(
    records: List[Dict[str, Any]],
    phash_max_dist: int = 6,
    dhash_max_dist: int = 6,
) -> Dict[str, Any]:
    """
    Detect exact (MD5) AND perceptual (pHash + dHash) duplicates across ALL sources.
    Uses 4-band 16-bit prefix bucketing on pHash so Hamming <= 3 matches are O(N)
    and exact pairwise checks run fast on smaller datasets (<= 5,000 images).
    Mutates records in-place with `duplicate_cluster_id` and `is_primary_copy`.
    """
    n = len(records)
    if n == 0:
        return {"total_records": 0, "duplicate_clusters": 0, "duplicate_images": 0, "cross_source_clusters": 0}

    uf = _UnionFind(n)

    # Pass 1: Exact MD5 duplicates (O(N))
    md5_buckets: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        if r.get("md5_hash"):
            md5_buckets[r["md5_hash"]].append(i)
    for idxs in md5_buckets.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Pass 2: Perceptual hash matching
    valid_indices = [i for i, r in enumerate(records) if r.get("phash_64") and not r.get("is_corrupt")]
    if len(valid_indices) <= 3000:
        # Exact pairwise check on 64-bit ints (fast in Python for <= 3000 images)
        p_ints = [int(records[i]["phash_64"], 16) for i in valid_indices]
        d_ints = [int(records[i]["dhash_64"], 16) for i in valid_indices]
        m = len(valid_indices)
        for a in range(m):
            ia = valid_indices[a]
            pa, da = p_ints[a], d_ints[a]
            for b in range(a + 1, m):
                ib = valid_indices[b]
                if uf.find(ia) == uf.find(ib):
                    continue
                p_dist = (pa ^ p_ints[b]).bit_count()
                d_dist = (da ^ d_ints[b]).bit_count()
                if p_dist <= phash_max_dist and d_dist <= dhash_max_dist + 4:
                    uf.union(ia, ib)
                elif d_dist <= dhash_max_dist and p_dist <= phash_max_dist + 4:
                    uf.union(ia, ib)
    else:
        # Multi-band LSH bucketing (4 bands x 16 bits) for O(N) large-scale matching
        bands: List[Dict[str, List[int]]] = [defaultdict(list) for _ in range(4)]
        for i in valid_indices:
            ph = records[i]["phash_64"]
            for b in range(4):
                bands[b][ph[b * 4 : (b + 1) * 4]].append(i)
        checked = set()
        for band in bands:
            for idxs in band.values():
                if len(idxs) < 2 or len(idxs) > 500:
                    continue
                for a_pos in range(len(idxs)):
                    ia = idxs[a_pos]
                    for b_pos in range(a_pos + 1, len(idxs)):
                        ib = idxs[b_pos]
                        pair = (ia, ib) if ia < ib else (ib, ia)
                        if pair in checked:
                            continue
                        checked.add(pair)
                        p_dist = hamming_distance_hex(records[ia]["phash_64"], records[ib]["phash_64"])
                        d_dist = hamming_distance_hex(records[ia]["dhash_64"], records[ib]["dhash_64"])
                        if p_dist <= phash_max_dist and d_dist <= dhash_max_dist + 4:
                            uf.union(ia, ib)

    # Group clusters and mark highest-resolution non-corrupt copy as primary
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    dup_cluster_count = 0
    dup_image_count = 0
    cross_source_clusters = 0

    for cid, idxs in enumerate(clusters.values(), start=1):
        cluster_label = f"CLU_{cid:06d}"
        # Prefer highest pixel resolution, then lossless PNG over JPG
        idxs_sorted = sorted(
            idxs,
            key=lambda k: (
                0 if not records[k].get("is_corrupt") else -1,
                int(records[k].get("width") or 0) * int(records[k].get("height") or 0),
                1 if str(records[k].get("file_format", "")).lower() == "png" else 0,
            ),
            reverse=True,
        )
        primary_idx = idxs_sorted[0]
        if len(idxs) > 1:
            dup_cluster_count += 1
            dup_image_count += len(idxs) - 1
            distinct_ds = {records[k]["dataset_id"] for k in idxs}
            if len(distinct_ds) > 1:
                cross_source_clusters += 1

        for k in idxs:
            records[k]["duplicate_cluster_id"] = cluster_label
            records[k]["is_primary_copy"] = (k == primary_idx)

    return {
        "total_records": n,
        "unique_clusters": len(clusters),
        "duplicate_clusters": dup_cluster_count,
        "duplicate_images_flagged": dup_image_count,
        "cross_source_duplicate_clusters": cross_source_clusters,
    }


def assign_leakage_free_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Assign train/val/test splits with ZERO patient leakage and ZERO duplicate leakage:
      - Step 1: Union-Find groups all images sharing EITHER `duplicate_cluster_id` OR `patient_id`.
      - Step 2: Assign entire atomic entity groups via 2D Stratification (canonical_label x dataset_id).
      - Corrupt images are marked 'excluded_corrupt'; non-primary duplicates inherit their cluster's
        split tag prefixed with 'dup_drop_' so they never leak into eval while preserving audit lineage.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6

    n = len(records)
    uf = _UnionFind(n)

    # Link by duplicate_cluster_id
    by_cluster: Dict[str, List[int]] = defaultdict(list)
    by_patient: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        if r.get("duplicate_cluster_id"):
            by_cluster[r["duplicate_cluster_id"]].append(i)
        if r.get("patient_id"):
            by_patient[r["patient_id"]].append(i)

    for bucket in (by_cluster, by_patient):
        for idxs in bucket.values():
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # Build atomic groups
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        if records[i].get("is_corrupt"):
            records[i]["recommended_split"] = "excluded_corrupt"
            continue
        groups[uf.find(i)].append(i)

    # Organize groups by dominant strat_key = canonical_label__dataset_id
    strata: Dict[str, List[List[int]]] = defaultdict(list)
    for idxs in groups.values():
        keys = [f"{records[k]['canonical_label']}__{records[k]['dataset_id']}" for k in idxs]
        dom_key = Counter(keys).most_common(1)[0][0]
        strata[dom_key].append(idxs)

    rng = np.random.default_rng(seed)
    split_counts = Counter()

    for strat_key, grp_list in sorted(strata.items()):
        # Deterministic shuffle of groups within each stratum
        order = rng.permutation(len(grp_list))
        ordered_groups = [grp_list[int(o)] for o in order]
        total_in_stratum = sum(len(g) for g in ordered_groups)
        target_train = total_in_stratum * train_ratio
        target_val = total_in_stratum * val_ratio

        c_train = c_val = c_test = 0
        for g in ordered_groups:
            # Greedy balance towards target ratios while keeping group intact
            if c_train < target_train or (c_val >= target_val and len(ordered_groups) == 1):
                assigned = "train"
                c_train += len(g)
            elif c_val < target_val:
                assigned = "val"
                c_val += len(g)
            else:
                assigned = "test"
                c_test += len(g)

            for idx in g:
                records[idx]["strat_key"] = f"{records[idx]['canonical_label']}__{records[idx]['dataset_id']}"
                if records[idx].get("is_primary_copy", True):
                    records[idx]["recommended_split"] = assigned
                    split_counts[assigned] += 1
                else:
                    records[idx]["recommended_split"] = f"dup_drop_{assigned}"
                    split_counts["dup_drop"] += 1

    return dict(split_counts)


# =============================================================================
# 5. Directory Scanner & Pre-EDA Audit Report Builder
# =============================================================================

def scan_image_directory(
    root_dir: str | Path,
    dataset_id: str,
    group: str,
    source: str,
    sub_source: str = "",
    anatomical_domain: str = "thoracic",
    default_label: Optional[str] = None,
    blur_threshold: float = 50.0,
) -> List[Dict[str, Any]]:
    """
    Scan a directory of images, compute quality/blur/border-artifact metrics + MD5/dHash/pHash,
    and return standardized canonical records ready for master merging.
    """
    root = Path(root_dir)
    records: List[Dict[str, Any]] = []
    if not root.exists():
        return records

    image_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for idx, p in enumerate(image_paths, start=1):
        # Infer label from immediate parent folder if default_label not provided
        label = default_label or p.parent.name
        patient_id, projection = parse_patient_and_projection(dataset_id, p)
        size_bytes = p.stat().st_size
        md5_val = compute_md5(p) if size_bytes > 0 else ""

        img_gray, channels, fmt = load_grayscale_safe(p)
        if img_gray is None or img_gray.size == 0:
            records.append({
                "image_uid": f"{dataset_id}_{idx:07d}",
                "dataset_id": dataset_id,
                "group": group,
                "source": source,
                "sub_source": sub_source or source,
                "anatomical_domain": anatomical_domain,
                "filepath": str(p.resolve()),
                "original_filename": p.name,
                "patient_id": patient_id,
                "projection_view": projection,
                "canonical_label": label,
                "multi_label_json": "{}",
                "mask_path": "",
                "bbox_json": "[]",
                "width": 0,
                "height": 0,
                "aspect_ratio": 0.0,
                "channels": 0,
                "file_format": fmt,
                "file_size_bytes": size_bytes,
                "is_corrupt": True,
                "laplacian_var": 0.0,
                "is_blur": False,
                "mean_intensity": 0.0,
                "std_intensity": 0.0,
                "border_text_risk_score": 0.0,
                "md5_hash": md5_val,
                "dhash_64": "",
                "phash_64": "",
                "duplicate_cluster_id": "",
                "is_primary_copy": False,
                "strat_key": f"{label}__{dataset_id}",
                "recommended_split": "excluded_corrupt",
            })
            continue

        h, w = img_gray.shape[:2]
        lap_var = float(cv2.Laplacian(img_gray, cv2.CV_64F).var())
        border_risk = compute_border_text_risk(img_gray)
        dhash = compute_dhash_64(img_gray)
        phash = compute_phash_64(img_gray)

        records.append({
            "image_uid": f"{dataset_id}_{idx:07d}",
            "dataset_id": dataset_id,
            "group": group,
            "source": source,
            "sub_source": sub_source or source,
            "anatomical_domain": anatomical_domain,
            "filepath": str(p.resolve()),
            "original_filename": p.name,
            "patient_id": patient_id,
            "projection_view": projection,
            "canonical_label": label,
            "multi_label_json": "{}",
            "mask_path": "",
            "bbox_json": "[]",
            "width": int(w),
            "height": int(h),
            "aspect_ratio": round(w / max(h, 1), 4),
            "channels": int(channels),
            "file_format": fmt,
            "file_size_bytes": int(size_bytes),
            "is_corrupt": False,
            "laplacian_var": round(lap_var, 4),
            "is_blur": lap_var < blur_threshold,
            "mean_intensity": round(float(np.mean(img_gray)), 2),
            "std_intensity": round(float(np.std(img_gray)), 2),
            "border_text_risk_score": border_risk,
            "md5_hash": md5_val,
            "dhash_64": dhash,
            "phash_64": phash,
            "duplicate_cluster_id": "",
            "is_primary_copy": True,
            "strat_key": f"{label}__{dataset_id}",
            "recommended_split": "",
        })

    return records


def save_master_index_csv(records: List[Dict[str, Any]], output_csv: str | Path) -> Path:
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=MASTER_SCHEMA_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    return out


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate per-source quality, blur, resolution, format, projection, and artifact stats."""
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_source[f"{r['dataset_id']} ({r['sub_source']})"].append(r)

    per_source_stats = {}
    for src_key, items in sorted(by_source.items()):
        valid = [x for x in items if not x.get("is_corrupt")]
        blur_cnt = sum(1 for x in valid if x.get("is_blur"))
        high_border_risk = sum(1 for x in valid if float(x.get("border_text_risk_score") or 0) >= 0.45)
        formats = Counter(x.get("file_format") for x in valid)
        labels = Counter(x.get("canonical_label") for x in valid)
        views = Counter(x.get("projection_view") for x in valid)
        widths = [int(x["width"]) for x in valid] or [0]
        heights = [int(x["height"]) for x in valid] or [0]
        per_source_stats[src_key] = {
            "total": len(items),
            "corrupt": len(items) - len(valid),
            "blur_count": blur_cnt,
            "blur_pct": round(100.0 * blur_cnt / max(len(valid), 1), 2),
            "high_border_artifact_count": high_border_risk,
            "high_border_artifact_pct": round(100.0 * high_border_risk / max(len(valid), 1), 2),
            "width_median": int(np.median(widths)),
            "height_median": int(np.median(heights)),
            "formats": dict(formats),
            "labels": dict(labels),
            "projection_views": dict(views),
        }

    return {
        "total_images": len(records),
        "per_source_breakdown": per_source_stats,
    }


def audit_existing_legacy_metadata(csv_path: str | Path) -> Dict[str, Any]:
    """Audit existing repo outputs/metadata_clean.csv (zero pandas) for baseline continuity."""
    p = Path(csv_path)
    if not p.exists():
        return {}
    rows = []
    with p.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rows.append(row)

    by_sub = defaultdict(list)
    for r in rows:
        key = f"{r.get('source', '')}/{r.get('sub_source', '')}"
        by_sub[key].append(r)

    breakdown = {}
    for k, items in sorted(by_sub.items()):
        labels = Counter(x.get("label") for x in items)
        fmts = Counter(x.get("format") for x in items)
        blurs = sum(1 for x in items if str(x.get("is_blur")).lower() == "true")
        corrupts = sum(1 for x in items if str(x.get("is_corrupt")).lower() == "true")
        widths = [int(float(x["width"])) for x in items if x.get("width")] or [0]
        heights = [int(float(x["height"])) for x in items if x.get("height")] or [0]
        breakdown[k] = {
            "count": len(items),
            "labels": dict(labels),
            "formats": dict(fmts),
            "blur_count": blurs,
            "blur_pct": round(100.0 * blurs / max(len(items), 1), 2),
            "corrupt_count": corrupts,
            "median_resolution": f"{int(np.median(widths))}x{int(np.median(heights))}",
        }
    return {
        "legacy_csv": str(p),
        "total_rows": len(rows),
        "sub_source_breakdown": breakdown,
    }
