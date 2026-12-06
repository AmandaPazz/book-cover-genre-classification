"""Load manifest splits into numpy arrays and prepare tensors, following the course notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.pipeline.step2b_select_single_label import single_label_genres
from src.utils.config import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# The 9 genres in taxonomy order. The class index used everywhere is the position in this list.
CLASSES: list[str] = single_label_genres(load_yaml(REPO_ROOT / "configs" / "taxonomy_rules.yaml")["classes"])


def load_split(
    data_dir: str | Path,
    split: str,
    size: tuple[int, int] = (100, 150),
) -> tuple[np.ndarray, np.ndarray]:
    """Read one split of the manifest. Returns X (N, H, W, 3) uint8 and y (N,) int64.

    size is (width, height); the default 100 x 150 keeps the usual book cover aspect ratio.
    """
    data_dir = Path(data_dir)
    manifest = pd.read_csv(data_dir / "processed" / "dataset_manifest.csv")
    rows = manifest[manifest["split"] == split].sort_values("work_key")
    if rows.empty:
        raise ValueError(f"No rows for split {split!r} in the manifest.")

    unknown = set(rows["label"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Labels not in CLASSES: {sorted(unknown)}")

    X = np.stack(
        [
            np.asarray(Image.open(data_dir / rel).convert("RGB").resize(size, Image.BILINEAR))
            for rel in rows["image_relpath"]
        ]
    )
    y = rows["label"].map(CLASSES.index).to_numpy(dtype=np.int64)
    return X, y


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """NHWC uint8 -> NCHW float in [0, 1]."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0


def to_uint8_tensor(X: np.ndarray) -> torch.Tensor:
    """NHWC uint8 -> NCHW uint8, a quarter of the memory of float. Convert per batch later."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()


def channel_stats(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and std. Call it on the train split only."""
    return X.mean(dim=(0, 2, 3), keepdim=True), X.std(dim=(0, 2, 3), keepdim=True)


def standardize(X: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (X - mean) / std


def augment_batch(xb: torch.Tensor, max_shift: int = 8, jitter: float = 0.1) -> torch.Tensor:
    """Train-time augmentation on a standardized batch: random shift plus light brightness/contrast jitter.

    No horizontal flip, because covers carry text.
    """
    n, _, h, w = xb.shape
    padded = torch.nn.functional.pad(xb, (max_shift,) * 4, mode="replicate")
    offsets = torch.randint(0, 2 * max_shift + 1, (n, 2)).tolist()
    shifted = torch.stack([padded[i, :, dy : dy + h, dx : dx + w] for i, (dy, dx) in enumerate(offsets)])
    # In standardized space, scaling acts like contrast and adding acts like brightness.
    scale = 1 + (torch.rand(n, 1, 1, 1, device=xb.device) * 2 - 1) * jitter
    shift = (torch.rand(n, 1, 1, 1, device=xb.device) * 2 - 1) * jitter
    return shifted * scale + shift
