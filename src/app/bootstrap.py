"""Automatic cloud bootstrap for downloading model weights and sample covers when outputs/ is absent."""

from __future__ import annotations

import os
import re
import tempfile
import urllib.parse
import zipfile
from pathlib import Path

import requests

from src.app import resolve_project_dirs

_DRIVE_FILE_RE = re.compile(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)")
_DRIVE_ID_RE = re.compile(r"[?&]id=([a-zA-Z0-9_-]+)")


def normalize_download_url(url: str) -> str:
    """Convert Google Drive share links into direct download URLs; leave direct links unchanged."""
    cleaned = url.strip()
    m = _DRIVE_FILE_RE.search(cleaned)
    if m:
        file_id = m.group(1)
        return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if "drive.google.com" in cleaned:
        m_id = _DRIVE_ID_RE.search(cleaned)
        if m_id:
            return f"https://drive.usercontent.google.com/download?id={m_id.group(1)}&export=download&confirm=t"
    return cleaned


def _safe_extract_zip(zip_path: Path, target_root: Path) -> int:
    """Safely extract a zip archive into target_root, blocking zip-slip path traversal."""
    root_resolved = target_root.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            dest = (target_root / member.filename).resolve()
            if not str(dest).startswith(str(root_resolved)):
                raise ValueError(f"Unsafe zip member path: {member.filename!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(dest, "wb") as dst:
                dst.write(src.read())
            extracted += 1
    return extracted


def download_and_extract_assets(url: str, target_root: str | Path, timeout_s: int = 180) -> int:
    """Download a deploy_assets.zip archive and extract outputs/ and sample covers into target_root."""
    target = Path(target_root)
    target.mkdir(parents=True, exist_ok=True)
    direct_url = normalize_download_url(url)

    session = requests.Session()
    resp = session.get(direct_url, stream=True, timeout=timeout_s, allow_redirects=True)
    resp.raise_for_status()

    # Handle older Google Drive confirmation cookies if returned.
    for key, val in resp.cookies.items():
        if key.startswith("download_warning"):
            parsed = urllib.parse.urlparse(direct_url)
            sep = "&" if parsed.query else "?"
            resp = session.get(f"{direct_url}{sep}confirm={val}", stream=True, timeout=timeout_s, allow_redirects=True)
            resp.raise_for_status()
            break

    content_type = resp.headers.get("Content-Type", "").lower()
    if "text/html" in content_type:
        raise RuntimeError(
            "The ASSETS_URL returned an HTML page instead of a zip file. "
            "Make sure the file is publicly shared (GitHub Release asset or public Google Drive link)."
        )

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                tmp.write(chunk)

    try:
        if not zipfile.is_zipfile(tmp_path):
            raise RuntimeError("Downloaded file is not a valid zip archive.")
        return _safe_extract_zip(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)


def get_configured_assets_url(secrets_mapping: dict | None = None) -> str | None:
    """Read ASSETS_URL from Streamlit secrets or TASI_ASSETS_URL environment variable."""
    if secrets_mapping is not None:
        try:
            val = secrets_mapping.get("ASSETS_URL")
            if val and str(val).strip():
                return str(val).strip()
        except Exception:
            pass
    env_val = os.environ.get("TASI_ASSETS_URL", "").strip()
    return env_val or None


def ensure_deploy_assets(
    repo_root: str | Path,
    assets_url: str | None = None,
) -> bool:
    """Ensure outputs/ is present locally, downloading deploy_assets.zip if a URL is provided.

    Returns True if outputs/ is available after this call, False otherwise.
    """
    root = Path(repo_root)
    if resolve_project_dirs(root).outputs_dir is not None:
        return True
    if not assets_url:
        return False
    download_and_extract_assets(assets_url, root)
    return resolve_project_dirs(root).outputs_dir is not None
