"""
Live Public Metadata & File-Manifest Scraper for all 14 X-Ray Datasets (Groups A-D).

Safely scrapes live metadata, exact byte sizes, licenses, DOIs, and direct download
file manifests from Mendeley Data API, Figshare API v2, GitHub REST API, Kaggle public
endpoints, PhysioNet, NIH Box, and Stanford ML Group — WITHOUT downloading gigabytes
of raw images onto low-space local disks.

Usage:
    python -m data_engineering.scraper --groups A B C D
"""

from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .registry import DatasetSpec, SourceEndpoint, get_datasets_by_group, OVERLAP_MATRIX


USER_AGENT = "XRay-DataEngineering-Auditor/1.0 (+https://github.com/pramacoder/Deteksi-Tuberkulosis-CNN)"
DEFAULT_TIMEOUT = 20


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, text/html;q=0.9"})
    return s


def _human_size(num_bytes: Optional[int]) -> str:
    if num_bytes is None or num_bytes < 0:
        return "Unknown"
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0:
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} PB"


def scrape_mendeley(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    """Scrape live metadata & full file manifest via Mendeley Data Public API."""
    base = f"https://data.mendeley.com/public-api/datasets/{ep.identifier}"
    params = {"version": ep.version} if ep.version else {}
    info: Dict[str, Any] = {"provider": "mendeley", "identifier": ep.identifier, "url": ep.url}

    r = sess.get(base, params=params, timeout=DEFAULT_TIMEOUT)
    info["http_status"] = r.status_code
    if r.status_code != 200:
        info["status"] = "ERROR"
        info["error"] = f"HTTP {r.status_code}"
        return info

    data = r.json()
    version = data.get("version") or ep.version or "1"
    info["status"] = "LIVE_VERIFIED"
    info["live_title"] = data.get("name")
    info["version"] = str(version)
    info["doi"] = data.get("doi", {}).get("id") if isinstance(data.get("doi"), dict) else data.get("doi")
    info["license"] = (
        data.get("data_licence", {}).get("short_name")
        if isinstance(data.get("data_licence"), dict)
        else str(data.get("data_licence", ""))
    )
    info["publish_date"] = data.get("publish_date")

    # Fetch top-level files via folder_id=root (Mendeley public API requirement)
    files_manifest: List[Dict[str, Any]] = []
    api_reported_bytes = int(data.get("size") or 0)
    total_bytes = 0
    folder_count = 0

    def walk_folder(folder_id: str = "root", prefix: str = "", depth: int = 0) -> None:
        nonlocal total_bytes, folder_count
        if depth > 3:
            return
        f_url = f"{base}/files"
        f_params = {"version": version, "folder_id": folder_id}
        rf = sess.get(f_url, params=f_params, timeout=DEFAULT_TIMEOUT)
        if rf.status_code != 200:
            return
        items = rf.json()
        if not isinstance(items, list):
            return
        for item in items:
            cd = item.get("content_details") or {}
            if not cd and item.get("id"):
                folder_count += 1
                sub_name = item.get("name") or item.get("filename") or ""
                walk_folder(item["id"], f"{prefix}{sub_name}/", depth + 1)
                continue
            size = int(cd.get("size") or 0)
            total_bytes += size
            files_manifest.append({
                "filename": f"{prefix}{item.get('filename', '')}",
                "size_bytes": size,
                "content_type": cd.get("content_type"),
                "sha256": cd.get("sha256_hash"),
                "download_url": cd.get("download_url"),
            })

    walk_folder("root")
    final_bytes = api_reported_bytes if api_reported_bytes > total_bytes else total_bytes
    info["file_count"] = len(files_manifest)
    info["folder_count"] = folder_count
    info["total_bytes"] = final_bytes
    info["total_size_human"] = _human_size(final_bytes) if final_bytes > 0 else "See nested folders"
    info["files_sample"] = files_manifest[:25]
    info["all_files_count"] = len(files_manifest)
    info["_full_manifest"] = files_manifest
    return info


def scrape_figshare(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    """Scrape live metadata & direct file URLs via Figshare REST API v2."""
    url = f"https://api.figshare.com/v2/articles/{ep.identifier}"
    info: Dict[str, Any] = {"provider": "figshare", "identifier": ep.identifier, "url": ep.url}

    r = sess.get(url, timeout=DEFAULT_TIMEOUT)
    info["http_status"] = r.status_code
    if r.status_code != 200:
        info["status"] = "ERROR"
        info["error"] = f"HTTP {r.status_code}"
        return info

    data = r.json()
    files = data.get("files") or []
    files_manifest = [
        {
            "filename": f.get("name"),
            "size_bytes": int(f.get("size") or 0),
            "md5": f.get("computed_md5") or f.get("supplied_md5"),
            "download_url": f.get("download_url"),
        }
        for f in files
    ]
    total_bytes = sum(f["size_bytes"] for f in files_manifest)

    info["status"] = "LIVE_VERIFIED"
    info["live_title"] = data.get("title")
    info["version"] = str(data.get("version", ""))
    info["doi"] = data.get("doi")
    info["license"] = (data.get("license") or {}).get("name")
    info["publish_date"] = data.get("published_date")
    info["file_count"] = len(files_manifest)
    info["total_bytes"] = total_bytes
    info["total_size_human"] = _human_size(total_bytes)
    info["files_sample"] = files_manifest[:25]
    info["_full_manifest"] = files_manifest
    return info


def scrape_github(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    """Scrape live repository metadata & top-level directory tree via GitHub REST API."""
    url = f"https://api.github.com/repos/{ep.identifier}"
    info: Dict[str, Any] = {"provider": "github", "identifier": ep.identifier, "url": ep.url}

    headers = {"Accept": "application/vnd.github+json"}
    gh_token = os.getenv("GITHUB_TOKEN")
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    r = sess.get(url, headers=headers, timeout=DEFAULT_TIMEOUT)
    info["http_status"] = r.status_code
    if r.status_code != 200:
        info["status"] = "ERROR"
        info["error"] = f"HTTP {r.status_code}"
        return info

    data = r.json()
    default_branch = data.get("default_branch", "master")
    repo_kb = int(data.get("size") or 0)
    info["status"] = "LIVE_VERIFIED"
    info["live_title"] = data.get("full_name")
    info["description"] = data.get("description")
    info["default_branch"] = default_branch
    info["stars"] = data.get("stargazers_count")
    info["license"] = (data.get("license") or {}).get("spdx_id")
    info["updated_at"] = data.get("pushed_at")
    info["total_bytes"] = repo_kb * 1024
    info["total_size_human"] = _human_size(repo_kb * 1024)
    info["archive_zip_url"] = f"https://github.com/{ep.identifier}/archive/refs/heads/{default_branch}.zip"

    # Fetch top-level contents
    rc = sess.get(f"{url}/contents", headers=headers, timeout=DEFAULT_TIMEOUT)
    files_manifest: List[Dict[str, Any]] = []
    if rc.status_code == 200 and isinstance(rc.json(), list):
        for item in rc.json():
            files_manifest.append({
                "filename": item.get("path"),
                "type": item.get("type"),
                "size_bytes": int(item.get("size") or 0),
                "download_url": item.get("download_url") or item.get("html_url"),
            })
    info["file_count"] = len(files_manifest)
    info["files_sample"] = files_manifest[:25]
    info["_full_manifest"] = files_manifest
    return info


def scrape_kaggle_public(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    """Check public reachability and extract JSON-LD/meta schema from Kaggle page (no auth needed for metadata)."""
    info: Dict[str, Any] = {"provider": ep.provider, "identifier": ep.identifier, "url": ep.url}

    r = sess.get(ep.url, timeout=DEFAULT_TIMEOUT, allow_redirects=True)
    info["http_status"] = r.status_code
    if r.status_code != 200:
        info["status"] = "AUTH_OR_RATE_LIMITED" if r.status_code in (401, 403, 429) else "ERROR"
        info["error"] = f"HTTP {r.status_code}"
        return info

    html = r.text
    info["status"] = "LIVE_VERIFIED"

    # Parse JSON-LD Schema.org Dataset metadata embedded by Kaggle
    ld_matches = re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for raw_ld in ld_matches:
        try:
            obj = json.loads(raw_ld.strip())
            if isinstance(obj, dict) and obj.get("@type") == "Dataset":
                info["live_title"] = obj.get("name")
                info["license"] = obj.get("license")
                info["version"] = str(obj.get("version", ""))
                dist = obj.get("distribution")
                if isinstance(dist, list) and dist:
                    dist = dist[0]
                if isinstance(dist, dict):
                    info["content_size_reported"] = dist.get("contentSize")
                    info["encoding_format"] = dist.get("encodingFormat")
                break
        except Exception:
            continue

    if not info.get("live_title"):
        m_title = re.search(r"<title>(.*?)</title>", html, flags=re.DOTALL | re.IGNORECASE)
        if m_title:
            info["live_title"] = re.sub(r"\s+", " ", m_title.group(1)).strip()

    info["auth_for_download"] = True
    return info


def scrape_generic_web(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    """Check public reachability and page metadata for PhysioNet, NIH Box, or Stanford ML Group."""
    info: Dict[str, Any] = {"provider": ep.provider, "identifier": ep.identifier, "url": ep.url}

    r = sess.get(ep.url, timeout=DEFAULT_TIMEOUT, allow_redirects=True)
    info["http_status"] = r.status_code
    if r.status_code != 200:
        info["status"] = "REACHABLE_RESTRICTED" if r.status_code in (401, 403) else "ERROR"
        info["error"] = f"HTTP {r.status_code}"
        return info

    html = r.text
    info["status"] = "LIVE_VERIFIED"
    m_title = re.search(r"<title>(.*?)</title>", html, flags=re.DOTALL | re.IGNORECASE)
    if m_title:
        info["live_title"] = re.sub(r"\s+", " ", m_title.group(1)).strip()

    # PhysioNet DOI / version extraction
    m_doi = re.search(r"10\.13026/[A-Za-z0-9._-]+", html)
    if m_doi:
        info["doi"] = m_doi.group(0)
    return info


def scrape_endpoint(sess: requests.Session, ep: SourceEndpoint) -> Dict[str, Any]:
    try:
        if ep.provider == "mendeley":
            return scrape_mendeley(sess, ep)
        elif ep.provider == "figshare":
            return scrape_figshare(sess, ep)
        elif ep.provider == "github":
            return scrape_github(sess, ep)
        elif ep.provider in ("kaggle", "kaggle_competition"):
            return scrape_kaggle_public(sess, ep)
        else:
            return scrape_generic_web(sess, ep)
    except Exception as e:
        return {
            "provider": ep.provider,
            "identifier": ep.identifier,
            "url": ep.url,
            "status": "NETWORK_ERROR",
            "error": f"{type(e).__name__}: {e}",
        }


def run_metadata_scrape(
    groups: Optional[List[str]] = None,
    output_dir: str | Path = "data_engineering/manifests",
) -> Dict[str, Any]:
    """Run live metadata scrape across selected groups and persist JSON + CSV manifests."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    datasets = get_datasets_by_group(groups)
    sess = _session()

    scraped_records: List[Dict[str, Any]] = []
    full_file_manifests: Dict[str, List[Dict[str, Any]]] = {}

    print(f"{'=' * 72}")
    print(f"LIVE METADATA SCRAPING — {len(datasets)} DATASETS (Groups: {groups or ['A','B','C','D']})")
    print(f"{'=' * 72}")

    for idx, ds in enumerate(datasets, 1):
        print(f"[{idx:02d}/{len(datasets):02d}] ({ds.group}) {ds.dataset_id} ...")
        ep_results = []
        for ep in ds.sources:
            res = scrape_endpoint(sess, ep)
            manifest = res.pop("_full_manifest", None)
            if manifest:
                full_file_manifests[f"{ds.dataset_id}__{ep.provider}"] = manifest
            ep_results.append(res)
            status_tag = res.get("status", "UNKNOWN")
            extra = res.get("total_size_human") or res.get("content_size_reported") or f"HTTP {res.get('http_status', '?')}"
            print(f"       -> {ep.provider:18s} | {status_tag:14s} | {extra}")
            time.sleep(0.25)

        rec = ds.to_dict()
        rec["live_scrape"] = ep_results
        scraped_records.append(rec)

    payload = {
        "generated_at_utc": dt.datetime.utcnow().isoformat() + "Z",
        "dataset_count": len(scraped_records),
        "total_estimated_size_gb": round(sum(d["est_size_gb"] for d in scraped_records), 2),
        "total_expected_images": sum(d["expected_image_count"] for d in scraped_records),
        "datasets": scraped_records,
        "overlap_matrix": OVERLAP_MATRIX,
    }

    # 1. Save full live registry JSON
    registry_json = out_path / "master_registry_live.json"
    registry_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Save downloadable public file manifests (Mendeley / Figshare / GitHub)
    files_json = out_path / "public_file_manifests.json"
    files_json.write_text(json.dumps(full_file_manifests, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Save flat summary CSV (zero pandas dependency)
    summary_csv = out_path / "master_registry_summary.csv"
    fieldnames = [
        "dataset_id", "group", "anatomical_domain", "name", "task_types",
        "expected_image_count", "est_size_gb", "primary_provider", "primary_status",
        "live_size_or_info", "doi", "license", "auth_required", "has_patient_id",
        "has_projection_meta", "has_masks", "has_bboxes", "known_overlap_with", "primary_url",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for rec in scraped_records:
            primary_ep = rec["sources"][0]
            primary_live = rec["live_scrape"][0] if rec["live_scrape"] else {}
            writer.writerow({
                "dataset_id": rec["dataset_id"],
                "group": rec["group"],
                "anatomical_domain": rec["anatomical_domain"],
                "name": rec["name"],
                "task_types": "|".join(rec["task_types"]),
                "expected_image_count": rec["expected_image_count"],
                "est_size_gb": rec["est_size_gb"],
                "primary_provider": primary_ep["provider"],
                "primary_status": primary_live.get("status", "UNKNOWN"),
                "live_size_or_info": primary_live.get("total_size_human") or primary_live.get("content_size_reported") or "",
                "doi": primary_live.get("doi") or "",
                "license": primary_live.get("license") or "",
                "auth_required": primary_ep["auth_required"],
                "has_patient_id": rec["has_patient_id"],
                "has_projection_meta": rec["has_projection_meta"],
                "has_masks": rec["has_masks"],
                "has_bboxes": rec["has_bboxes"],
                "known_overlap_with": "|".join(rec["known_overlap_with"]),
                "primary_url": primary_ep["url"],
            })

    print(f"\nSaved manifests to: {out_path.resolve()}")
    print(f"  - {registry_json.name}")
    print(f"  - {files_json.name} ({len(full_file_manifests)} public file trees)")
    print(f"  - {summary_csv.name}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape live metadata for all 14 X-Ray public datasets.")
    parser.add_argument("--groups", nargs="+", default=["A", "B", "C", "D"], help="Dataset groups (A B C D)")
    parser.add_argument("--output-dir", default="data_engineering/manifests", help="Output directory")
    args = parser.parse_args()
    run_metadata_scrape(groups=args.groups, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
