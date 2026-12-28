"""
Storage-Safe Unified Multi-Source Downloader for X-Ray Master Lakehouse (Groups A-D).

Features:
  - Pre-flight disk space guardrail (prevents filling up low-space disks like local C:)
  - Public direct API downloaders (Mendeley Data API, Figshare API v2, GitHub Archive)
  - Authenticated Kaggle loader via kagglehub / Kaggle CLI (supports interactive token or kaggle.json)
  - Guided PhysioNet downloader for VinDr-CXR
  - Metadata/Manifest-only mode for safe inspection on low-storage machines

Usage:
    python -m data_engineering.downloader --groups A --output-dir D:/xray_lakehouse --mode full
    python -m data_engineering.downloader --datasets fracatlas mendeley_tb_2024 --output-dir ./raw_data
    python -m data_engineering.downloader --groups A B C D --dry-run
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import requests

from .registry import DatasetSpec, SourceEndpoint, get_dataset_by_id, get_datasets_by_group
from .scraper import USER_AGENT, scrape_endpoint


def get_free_disk_gb(path: str | Path) -> float:
    p = Path(path).resolve()
    while not p.exists() and p.parent != p:
        p = p.parent
    usage = shutil.disk_usage(p)
    return usage.free / (1024 ** 3)


def check_disk_guardrail(datasets: List[DatasetSpec], output_dir: str | Path, safety_multiplier: float = 1.35) -> Dict:
    required_gb = round(sum(d.est_size_gb for d in datasets) * safety_multiplier, 2)
    free_gb = round(get_free_disk_gb(output_dir), 2)
    ok = free_gb >= required_gb
    return {
        "output_dir": str(Path(output_dir).resolve()),
        "free_gb": free_gb,
        "estimated_raw_gb": round(sum(d.est_size_gb for d in datasets), 2),
        "required_with_margin_gb": required_gb,
        "sufficient_space": ok,
    }


BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def _stream_download(
    url: str,
    dest: Path,
    expected_md5: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    [SKIP] Already exists: {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    h_md5 = hashlib.md5() if expected_md5 else None
    h_sha = hashlib.sha256() if expected_sha256 else None
    req_headers = {**BROWSER_HEADERS, **(extra_headers or {})}

    with requests.get(url, headers=req_headers, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        with tmp.open("wb") as fp:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fp.write(chunk)
                downloaded += len(chunk)
                if h_md5:
                    h_md5.update(chunk)
                if h_sha:
                    h_sha.update(chunk)

    if h_md5 and h_md5.hexdigest().lower() != expected_md5.lower():
        tmp.unlink(missing_ok=True)
        raise ValueError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {h_md5.hexdigest()}")
    if h_sha and h_sha.hexdigest().lower() != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {h_sha.hexdigest()}")

    tmp.rename(dest)
    print(f"    [OK] Downloaded {dest.name} ({downloaded / (1024**2):.2f} MB)")
    return dest


def _extract_if_zip(file_path: Path, extract_dir: Path) -> None:
    if file_path.suffix.lower() == ".zip":
        print(f"    [EXTRACT] Unzipping {file_path.name} -> {extract_dir}")
        with zipfile.ZipFile(file_path, "r") as zf:
            zf.extractall(extract_dir)


def configure_kaggle_credentials(
    username: Optional[str] = None,
    key: Optional[str] = None,
    api_token: Optional[str] = None,
) -> bool:
    """
    Configure Kaggle credentials supporting BOTH:
      1. Modern Bearer API Token: `KAGGLE_API_TOKEN` (starts with `KGAT_...`)
      2. Legacy credentials: `KAGGLE_USERNAME` + `KAGGLE_KEY` or `~/.kaggle/kaggle.json`
      3. Google Colab Secrets (`userdata.get("KAGGLE_API_TOKEN")`, etc.)
    """
    if api_token:
        os.environ["KAGGLE_API_TOKEN"] = api_token.strip()
        return True

    if username and key:
        os.environ["KAGGLE_USERNAME"] = username.strip()
        os.environ["KAGGLE_KEY"] = key.strip()
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        kj = kaggle_dir / "kaggle.json"
        kj.write_text(json.dumps({"username": username.strip(), "key": key.strip()}), encoding="utf-8")
        try:
            os.chmod(kj, 0o600)
        except Exception:
            pass
        return True

    if os.getenv("KAGGLE_API_TOKEN"):
        return True
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return True

    # Auto-check Google Colab Secrets if running inside Colab
    try:
        from google.colab import userdata  # type: ignore
        for secret_name in ("KAGGLE_API_TOKEN", "KAGGLE_TOKEN"):
            try:
                tok = userdata.get(secret_name)
                if tok and tok.strip():
                    os.environ["KAGGLE_API_TOKEN"] = tok.strip()
                    return True
            except Exception:
                pass
        try:
            u = userdata.get("KAGGLE_USERNAME")
            k = userdata.get("KAGGLE_KEY")
            if u and k:
                os.environ["KAGGLE_USERNAME"] = u.strip()
                os.environ["KAGGLE_KEY"] = k.strip()
                return True
        except Exception:
            pass
    except ImportError:
        pass

    return False


def _stream_download_with_headers(url: str, dest: Path, headers: Dict[str, str]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    [SKIP] Already exists: {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req_headers = {"User-Agent": USER_AGENT, **headers}
    with requests.get(url, headers=req_headers, stream=True, timeout=120, allow_redirects=True) as r:
        r.raise_for_status()
        downloaded = 0
        with tmp.open("wb") as fp:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fp.write(chunk)
                downloaded += len(chunk)
    tmp.rename(dest)
    print(f"    [OK] Downloaded {dest.name} ({downloaded / (1024**2):.2f} MB)")
    return dest


def download_dataset(
    ds: DatasetSpec,
    output_dir: str | Path,
    extract: bool = True,
    prefer_public: bool = True,
) -> Dict:
    """Download a single registered dataset into output_dir/<group>/<dataset_id>."""
    target_dir = Path(output_dir) / f"group_{ds.group}" / ds.dataset_id
    target_dir.mkdir(parents=True, exist_ok=True)

    # Order endpoints: prefer non-auth public sources (Mendeley / Figshare / GitHub) when available
    endpoints = list(ds.sources)
    if prefer_public:
        endpoints.sort(key=lambda e: (1 if e.auth_required else 0))

    sess = requests.Session()
    sess.headers.update(BROWSER_HEADERS)
    last_error = ""

    for ep in endpoints:
        print(f"\n[{ds.group}] {ds.dataset_id} via {ep.provider} ({ep.identifier})")
        try:
            if ep.provider == "mendeley":
                meta = scrape_endpoint(sess, ep)
                manifest = meta.get("_full_manifest") or []
                if not manifest:
                    print(f"    [WARN] No direct archive listed via Mendeley API for {ep.identifier} (nested folders). Download manually or use mirror: {ep.url}")
                    last_error = "Mendeley nested folders require manual zip download"
                    continue
                for item in manifest:
                    dl_url = item.get("download_url")
                    if not dl_url:
                        continue
                    fname = item["filename"].lstrip("/")
                    # Skip unrelated 5.8 GB retinal OCT tarball when fetching Guangzhou Chest X-Ray
                    if ds.dataset_id == "guangzhou_pneumonia" and "oct" in fname.lower():
                        print(f"    [SKIP NON-XRAY] Skipping {fname} (retinal OCT, not Chest X-Ray)")
                        continue
                    dest = target_dir / fname
                    _stream_download(
                        dl_url,
                        dest,
                        expected_sha256=item.get("sha256"),
                        extra_headers={"Referer": ep.url},
                    )
                    if extract and dest.suffix.lower() == ".zip":
                        _extract_if_zip(dest, dest.parent)
                return {"dataset_id": ds.dataset_id, "provider": "mendeley", "status": "DOWNLOADED", "path": str(target_dir)}

            elif ep.provider == "figshare":
                meta = scrape_endpoint(sess, ep)
                manifest = meta.get("_full_manifest") or []
                for item in manifest:
                    dl_url = item.get("download_url")
                    if not dl_url:
                        continue
                    dest = target_dir / item["filename"]
                    _stream_download(dl_url, dest, expected_md5=item.get("md5"), extra_headers={"Referer": ep.url})
                    if extract and dest.suffix.lower() == ".zip":
                        _extract_if_zip(dest, target_dir)
                return {"dataset_id": ds.dataset_id, "provider": "figshare", "status": "DOWNLOADED", "path": str(target_dir)}

            elif ep.provider == "github":
                meta = scrape_endpoint(sess, ep)
                archive_url = meta.get("archive_zip_url")
                if archive_url:
                    dest = target_dir / f"{ds.dataset_id}.zip"
                    _stream_download(archive_url, dest)
                    if extract:
                        _extract_if_zip(dest, target_dir)
                    return {"dataset_id": ds.dataset_id, "provider": "github", "status": "DOWNLOADED", "path": str(target_dir)}

            elif ep.provider in ("kaggle", "kaggle_competition"):
                if not configure_kaggle_credentials():
                    print(
                        f"    [AUTH REQUIRED] Skipping Kaggle {ep.identifier} — "
                        "set KAGGLE_API_TOKEN (KGAT_...) or ~/.kaggle/kaggle.json."
                    )
                    last_error = "Kaggle auth required"
                    continue

                api_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
                # Path A: Direct Bearer REST download when KAGGLE_API_TOKEN (KGAT_...) is active
                if api_token:
                    if ep.provider == "kaggle":
                        dl_url = f"https://www.kaggle.com/api/v1/datasets/download/{ep.identifier}"
                    else:
                        dl_url = f"https://www.kaggle.com/api/v1/competitions/data/download-all/{ep.identifier}"
                    zip_dest = target_dir / f"{ds.dataset_id}.zip"
                    try:
                        _stream_download_with_headers(dl_url, zip_dest, {"Authorization": f"Bearer {api_token}"})
                        if extract:
                            _extract_if_zip(zip_dest, target_dir)
                        return {"dataset_id": ds.dataset_id, "provider": ep.provider, "status": "DOWNLOADED", "path": str(target_dir)}
                    except Exception as bearer_err:
                        print(f"    [WARN] Direct Bearer download fallback ({bearer_err}); trying kagglehub...")

                # Path B: kagglehub
                import kagglehub  # type: ignore
                if ep.provider == "kaggle":
                    cached_path = kagglehub.dataset_download(ep.identifier)
                else:
                    cached_path = kagglehub.competition_download(ep.identifier)
                marker = target_dir / "_kagglehub_path.txt"
                marker.write_text(str(cached_path), encoding="utf-8")
                print(f"    [OK] KaggleHub ready at: {cached_path}")
                return {"dataset_id": ds.dataset_id, "provider": ep.provider, "status": "DOWNLOADED", "path": str(cached_path)}

            elif ep.provider == "physionet":
                pn_user = os.getenv("PHYSIONET_USER")
                if not pn_user:
                    cmd = f"wget -r -N -c -np --user <YOUR_PHYSIONET_USER> --ask-password {ep.url} -P {target_dir}"
                    print(f"    [AUTH REQUIRED] PhysioNet credentialed access needed. Run:\n      {cmd}")
                    last_error = "PhysioNet credentialed access required"
                    continue
        except Exception as err:
            last_error = f"{type(err).__name__}: {err}"
            print(f"    [WARN] {ep.provider} failed ({last_error}). Trying next mirror if available...")
            continue

    return {
        "dataset_id": ds.dataset_id,
        "status": "SKIPPED_OR_FAILED",
        "error": last_error or "No downloadable mirror succeeded",
        "path": str(target_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Storage-safe multi-source downloader for X-Ray datasets (Groups A-D).")
    parser.add_argument("--groups", nargs="+", default=None, help="Groups to download (A B C D)")
    parser.add_argument("--datasets", nargs="+", default=None, help="Specific dataset_ids to download")
    parser.add_argument("--output-dir", default="./xray_lakehouse/raw", help="Destination root directory")
    parser.add_argument("--dry-run", action="store_true", help="Only run disk-space guardrail & download plan")
    parser.add_argument("--force", action="store_true", help="Bypass disk-space guardrail (NOT recommended)")
    parser.add_argument("--no-extract", action="store_true", help="Keep downloaded zip archives compressed")
    args = parser.parse_args()

    if args.datasets:
        selected = [get_dataset_by_id(d) for d in args.datasets]
    else:
        selected = get_datasets_by_group(args.groups or ["A"])

    check = check_disk_guardrail(selected, args.output_dir)
    print("=" * 72)
    print("PRE-FLIGHT STORAGE GUARDRAIL CHECK")
    print("=" * 72)
    print(f"  Destination         : {check['output_dir']}")
    print(f"  Selected datasets   : {[d.dataset_id for d in selected]}")
    print(f"  Estimated raw size  : {check['estimated_raw_gb']:.2f} GB")
    print(f"  Required (1.35x)    : {check['required_with_margin_gb']:.2f} GB")
    print(f"  Available free disk : {check['free_gb']:.2f} GB")
    print(f"  Guardrail passed    : {'YES' if check['sufficient_space'] else 'NO — INSUFFICIENT SPACE!'}")

    if args.dry_run:
        print("\n[DRY RUN] No files downloaded.")
        return

    if not check["sufficient_space"] and not args.force:
        raise SystemExit(
            f"\n[ABORTED] Disk space insufficient ({check['free_gb']:.2f} GB free < "
            f"{check['required_with_margin_gb']:.2f} GB required). "
            f"Run this script in Google Colab / Kaggle / external drive, or narrow --datasets."
        )

    results = []
    for ds in selected:
        res = download_dataset(ds, args.output_dir, extract=not args.no_extract)
        results.append(res)

    summary_path = Path(args.output_dir) / "download_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDownload summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
