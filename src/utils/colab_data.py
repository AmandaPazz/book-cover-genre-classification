"""Bring the finished dataset from Google Drive to the Colab disk, preferably from a single zip."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd

# A Drive shortcut every group member has; holds processed/ and images/clean/ relative to the data dir.
DRIVE_ZIP_PATH = Path("/content/drive/MyDrive/tasi_images_clean.zip")
DATASET_DIRS = ("processed", "images/clean")


def missing_images(data_dir: str | Path) -> list[str]:
    """image_relpath values from the manifest that do not exist under data_dir."""
    data_dir = Path(data_dir)
    manifest = pd.read_csv(data_dir / "processed" / "dataset_manifest.csv")
    return [rel for rel in manifest["image_relpath"] if not (data_dir / rel).is_file()]


def _rsync(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)  # rsync only creates the last level of the destination
    subprocess.run(["rsync", "-a", f"{src}/", f"{dst}/"], check=True)


def prepare_local_data(drive_data_dir: str | Path, local_data_dir: str | Path, zip_path: str | Path = DRIVE_ZIP_PATH) -> str:
    """Copy the dataset to local_data_dir from the zip if it exists, else rsync the folders from drive_data_dir.

    Returns "zip" or "rsync". Raises if the manifest or any image it lists is missing afterwards.
    """
    start = time.time()
    local_data_dir, zip_path = Path(local_data_dir), Path(zip_path)
    local_data_dir.mkdir(parents=True, exist_ok=True)

    if zip_path.is_file():
        source = "zip"
        # One large copy off Drive is much faster than reading thousands of small files from it.
        with tempfile.TemporaryDirectory() as tmp:
            local_zip = Path(tmp) / zip_path.name
            shutil.copyfile(zip_path, local_zip)
            with zipfile.ZipFile(local_zip) as zf:
                zf.extractall(local_data_dir)
    else:
        source = "rsync"
        for sub in DATASET_DIRS:
            _rsync(Path(drive_data_dir) / sub, local_data_dir / sub)
    print(f"Dataset copied to {local_data_dir} by {source} in {time.time() - start:.0f} s")

    if not (local_data_dir / "processed" / "dataset_manifest.csv").is_file():
        raise FileNotFoundError(
            f"No processed/dataset_manifest.csv in {local_data_dir}. The dataset must be on Drive first "
            f"({zip_path} or {drive_data_dir}); run notebooks/run_pipeline_colab.ipynb to build it."
        )
    missing = missing_images(local_data_dir)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images listed in the manifest are missing from {local_data_dir}, "
            f"e.g. {missing[:5]}. Rebuild the zip at the end of run_pipeline_colab.ipynb."
        )
    return source


def build_zip(data_dir: str | Path, zip_path: str | Path) -> Path:
    """Zip processed/ and images/clean/ of data_dir (paths relative to it) and copy the zip to zip_path."""
    data_dir, zip_path = Path(data_dir), Path(zip_path)
    with tempfile.TemporaryDirectory() as tmp:
        local_zip = Path(tmp) / zip_path.name
        # JPEGs are already compressed, so storing them is as small and much faster.
        with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for sub in DATASET_DIRS:
                for path in sorted((data_dir / sub).rglob("*")):
                    if path.is_file():
                        zf.write(path, path.relative_to(data_dir).as_posix())
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_zip, zip_path)
    return zip_path
