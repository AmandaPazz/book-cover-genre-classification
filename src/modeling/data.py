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


def augment_batch_strong(
    xb: torch.Tensor,
    max_shift: int = 10,
    jitter: float = 0.15,
    max_angle: float = 7.0,
    blur_prob: float = 0.15,
    erase_prob: float = 0.25,
) -> torch.Tensor:
    """Stronger train-time augmentation for standardized batches, without horizontal flip.

    Applies random translation, small rotation, brightness/contrast/channel jitter,
    occasional mild Gaussian blur and small rectangular cutout.
    """
    n, c, h, w = xb.shape
    device, dtype = xb.device, xb.dtype

    # 1. Random shift using border replication to avoid artificial black borders.
    padded = torch.nn.functional.pad(xb, (max_shift,) * 4, mode="replicate")
    offsets = torch.randint(0, 2 * max_shift + 1, (n, 2)).tolist()
    out = torch.stack([padded[i, :, dy : dy + h, dx : dx + w] for i, (dy, dx) in enumerate(offsets)])

    # 2. Small in-plane rotation (+/- max_angle degrees).
    if max_angle > 0:
        angles = (torch.rand(n, device=device, dtype=dtype) * 2 - 1) * (max_angle * np.pi / 180.0)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        zeros = torch.zeros(n, device=device, dtype=dtype)
        theta = torch.stack(
            [
                torch.stack([cos_a, -sin_a, zeros], dim=-1),
                torch.stack([sin_a, cos_a, zeros], dim=-1),
            ],
            dim=1,
        )
        grid = torch.nn.functional.affine_grid(theta, size=out.size(), align_corners=False)
        out = torch.nn.functional.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 3. Brightness/contrast jitter plus mild per-channel tint variation.
    if jitter > 0:
        scale = 1 + (torch.rand(n, 1, 1, 1, device=device, dtype=dtype) * 2 - 1) * jitter
        shift = (torch.rand(n, 1, 1, 1, device=device, dtype=dtype) * 2 - 1) * jitter
        channel_scale = 1 + (torch.rand(n, c, 1, 1, device=device, dtype=dtype) * 2 - 1) * (jitter * 0.4)
        out = out * scale * channel_scale + shift

    # 4. Mild 3x3 Gaussian blur on a random subset of covers.
    if blur_prob > 0:
        blur_mask = torch.rand(n, device=device) < blur_prob
        if blur_mask.any():
            kernel_2d = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                device=device,
                dtype=dtype,
            ) / 16.0
            kernel = kernel_2d.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
            padded_blur = torch.nn.functional.pad(out[blur_mask], (1, 1, 1, 1), mode="replicate")
            out[blur_mask] = torch.nn.functional.conv2d(padded_blur, kernel, groups=c)

    # 5. Small random cutout filled with 0.0 (the standardized channel mean).
    if erase_prob > 0:
        erase_mask = torch.rand(n, device=device) < erase_prob
        area = float(h * w)
        for idx in torch.where(erase_mask)[0].tolist():
            target_area = float(torch.empty(1).uniform_(0.02, 0.10).item()) * area
            aspect = float(torch.empty(1).uniform_(0.5, 2.0).item())
            eh = max(1, min(h, int(round((target_area * aspect) ** 0.5))))
            ew = max(1, min(w, int(round((target_area / aspect) ** 0.5))))
            top = int(torch.randint(0, max(1, h - eh + 1), (1,)).item())
            left = int(torch.randint(0, max(1, w - ew + 1), (1,)).item())
            out[idx, :, top : top + eh, left : left + ew] = 0.0

    return out


def augment_batch_medium(xb: torch.Tensor) -> torch.Tensor:
    """Balanced train-time augmentation (milder rotation, blur, and cutout) without horizontal flip."""
    return augment_batch_strong(
        xb,
        max_shift=8,
        jitter=0.12,
        max_angle=5.0,
        blur_prob=0.10,
        erase_prob=0.15,
    )
