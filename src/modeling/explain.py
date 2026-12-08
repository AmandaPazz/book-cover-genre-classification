"""Error explanation for the final model (notebook 05).

Optional and self-contained: nothing else imports this module, so deleting it together with
notebooks/05_explain_errors.ipynb and tests/test_explain.py removes the feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from src.modeling.data import CLASSES, standardize, to_tensor, to_uint8_tensor
from src.modeling.features import extract_features_batch
from src.modeling.models import build_cnn, build_resnet18, imagenet_transform
from src.modeling.utils import get_device


def load_images(data_dir: str | Path, relpaths, size: tuple[int, int]) -> np.ndarray:
    """Covers as NHWC uint8, in the order given, resized like load_split does."""
    return np.stack(
        [np.asarray(Image.open(Path(data_dir) / rel).convert("RGB").resize(size, Image.BILINEAR)) for rel in relpaths]
    )


@dataclass
class FinalModel:
    name: str
    model: object  # nn.Module, or the sklearn pipeline for features_linear
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None

    def inputs(self, X: np.ndarray) -> torch.Tensor:
        """NHWC uint8 covers -> the float tensor the network was trained on."""
        if self.name == "custom_cnn":
            return standardize(to_tensor(X), self.mean, self.std)
        return imagenet_transform(to_uint8_tensor(X))

    @torch.no_grad()
    def embed(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Representation the classifier sees: the standardized features, or the layer before the last Linear."""
        if self.name == "features_linear":
            return self.model[:-1].transform(extract_features_batch(X))
        if self.name == "custom_cnn":
            body = self.model[:-1]
        else:
            body = nn.Sequential(*list(self.model.children())[:-1], nn.Flatten())
        body.eval()
        device = next(body.parameters()).device
        return np.concatenate(
            [body(self.inputs(X[i : i + batch_size]).to(device)).cpu().numpy() for i in range(0, len(X), batch_size)]
        )

    def cam_layer(self) -> nn.Module | None:
        if self.name == "custom_cnn":
            return [m for m in self.model if isinstance(m, nn.Conv2d)][-1]
        if self.name == "transfer_resnet18":
            return self.model.layer4
        return None


def load_final_model(name: str, final_dir: str | Path) -> FinalModel:
    """Rebuild the chosen model from the weights notebook 04 copied to final_dir."""
    final_dir = Path(final_dir)
    if name == "features_linear":
        return FinalModel(name, joblib.load(final_dir / "model.joblib"))
    ckpt = torch.load(final_dir / "model.pt", map_location="cpu")
    if name == "custom_cnn":
        adaptive_pool = ckpt.get("adaptive_pool")
        model = build_cnn(
            dropout=ckpt["dropout"],
            batch_norm=bool(ckpt.get("batch_norm", False)),
            adaptive_pool=tuple(adaptive_pool) if adaptive_pool is not None else None,
            double_conv=bool(ckpt.get("double_conv", False)),
        )
    elif name == "transfer_resnet18":
        model = build_resnet18(pretrained=False, dropout=float(ckpt.get("dropout", 0.0)))
    else:
        raise ValueError(f"Unknown candidate {name!r}")
    model.load_state_dict(ckpt["state_dict"])
    model.to(get_device()).eval()
    return FinalModel(name, model, ckpt.get("mean"), ckpt.get("std"))


def top_confused_pairs(cm, classes: list[str] = CLASSES, k: int = 5) -> pd.DataFrame:
    """The k largest off-diagonal cells of the confusion matrix (rows = true, columns = predicted)."""
    off = np.array(cm, dtype=np.int64)
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off, axis=None, kind="stable")[:k]
    rows = [
        {"true": classes[i], "predicted": classes[j], "count": int(off[i, j])}
        for i, j in zip(*np.unravel_index(flat, off.shape))
        if off[i, j] > 0
    ]
    return pd.DataFrame(rows, columns=["true", "predicted", "count"])


def nearest_neighbors(query: np.ndarray, reference: np.ndarray, k: int = 4) -> np.ndarray:
    """Indices (n_query, k) of the k most cosine-similar reference rows, most similar first."""
    q = query / np.linalg.norm(query, axis=1, keepdims=True).clip(min=1e-12)
    r = reference / np.linalg.norm(reference, axis=1, keepdims=True).clip(min=1e-12)
    return np.argsort(-(q @ r.T), axis=1, kind="stable")[:, :k]


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor, class_idx=None) -> np.ndarray:
    """Grad-CAM heatmaps (N, H, W) in [0, 1] at the input's size, for class_idx (default: the predicted class)."""
    store = {}

    def hook(_module, _inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(hook)
    try:
        model.eval()
        model.zero_grad()
        x = x.to(next(model.parameters()).device)
        logits = model(x.clone().requires_grad_(True))
        idx = logits.argmax(dim=1) if class_idx is None else torch.as_tensor(class_idx).view(-1)
        logits.gather(1, idx.view(-1, 1)).sum().backward()
    finally:
        handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    lo = cam.amin(dim=(1, 2), keepdim=True)
    hi = cam.amax(dim=(1, 2), keepdim=True)
    return ((cam - lo) / (hi - lo).clamp(min=1e-8)).detach().cpu().numpy()


def cover_grid(images, titles, path: str | Path, ncols: int = 4, heatmaps=None, title: str = "") -> plt.Figure:
    """Covers in a grid with a title each, optionally with a heatmap overlay. Saved to path."""
    n = len(images)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.4, nrows * 3.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, ax in enumerate(axes.ravel()[:n]):
        ax.imshow(images[k])
        if heatmaps is not None:
            ax.imshow(heatmaps[k], cmap="jet", alpha=0.4)
        ax.set_title(titles[k], fontsize=7)
    if n == 0:
        axes[0, 0].text(0.5, 0.5, "Nothing to show", ha="center", va="center")
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def per_class_topk_table(
    y_true,
    probs: np.ndarray,
    classes: list[str] = CLASSES,
    k: int = 3,
) -> pd.DataFrame:
    """Compute Top-1, Top-k, and near-miss rate (wrong Top-1 recovered in Top-k) per genre."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    k = min(int(k), probs.shape[1])
    y_pred = probs.argmax(axis=1)
    top_k_preds = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    in_top_k = np.any(top_k_preds == y_true[:, None], axis=1)

    rows = []
    for idx, genre in enumerate(classes):
        mask = y_true == idx
        support = int(mask.sum())
        wrong_mask = mask & (y_pred != y_true)
        wrong_count = int(wrong_mask.sum())
        wrong_in_topk = int((wrong_mask & in_top_k).sum())
        top1_acc = float((mask & (y_pred == y_true)).sum() / support) if support > 0 else 0.0
        topk_acc = float((mask & in_top_k).sum() / support) if support > 0 else 0.0
        near_miss_rate = float(wrong_in_topk / wrong_count) if wrong_count > 0 else 0.0
        rows.append(
            {
                "genre": genre,
                "support": support,
                "top_1_acc": top1_acc,
                f"top_{k}_acc": topk_acc,
                "wrong_count": wrong_count,
                f"wrong_in_top_{k}": wrong_in_topk,
                "near_miss_rate": near_miss_rate,
            }
        )
    return pd.DataFrame(rows)


def plot_topk_by_genre(table: pd.DataFrame, path: str | Path, k: int = 3) -> plt.Figure:
    """Plot horizontal grouped bars comparing Top-1 and Top-k accuracy per genre."""
    topk_col = f"top_{k}_acc"
    ordered = table.sort_values("top_1_acc", ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars1 = ax.barh(y - height / 2, ordered["top_1_acc"], height=height, label="Top-1", color="#4C78A8")
    barsk = ax.barh(y + height / 2, ordered[topk_col], height=height, label=f"Top-{k}", color="#72B7B2")

    mean_top1 = float(ordered["top_1_acc"].mean()) if len(ordered) else 0.0
    mean_topk = float(ordered[topk_col].mean()) if len(ordered) else 0.0
    ax.axvline(mean_top1, color="#4C78A8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvline(mean_topk, color="#2A7B76", linestyle="--", linewidth=1.0, alpha=0.8)

    for bar in list(bars1) + list(barsk):
        val = bar.get_width()
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)

    ax.set_yticks(y, ordered["genre"])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Accuracy")
    ax.set_title(f"Top-1 vs Top-{k} test accuracy by genre")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def confidence_histogram(confidence: np.ndarray, correct: np.ndarray, path: str | Path) -> plt.Figure:
    """Predicted-class probability for correct vs wrong predictions."""
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(confidence[correct], bins=bins, alpha=0.6, label=f"correct ({int(correct.sum())})")
    ax.hist(confidence[~correct], bins=bins, alpha=0.6, label=f"wrong ({int((~correct).sum())})")
    ax.set_xlabel("probability of the predicted class")
    ax.set_ylabel("test covers")
    ax.legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def per_class_topk_table(
    y_true,
    probs: np.ndarray,
    classes: list[str] = CLASSES,
    k: int = 3,
) -> pd.DataFrame:
    """Compute Top-1, Top-k, and near-miss rate (wrong Top-1 recovered in Top-k) per genre."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    k = min(int(k), probs.shape[1])
    y_pred = probs.argmax(axis=1)
    top_k_preds = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    in_top_k = np.any(top_k_preds == y_true[:, None], axis=1)

    rows = []
    for idx, genre in enumerate(classes):
        mask = y_true == idx
        support = int(mask.sum())
        wrong_mask = mask & (y_pred != y_true)
        wrong_count = int(wrong_mask.sum())
        wrong_in_topk = int((wrong_mask & in_top_k).sum())
        top1_acc = float((mask & (y_pred == y_true)).sum() / support) if support > 0 else 0.0
        topk_acc = float((mask & in_top_k).sum() / support) if support > 0 else 0.0
        near_miss_rate = float(wrong_in_topk / wrong_count) if wrong_count > 0 else 0.0
        rows.append(
            {
                "genre": genre,
                "support": support,
                "top_1_acc": top1_acc,
                f"top_{k}_acc": topk_acc,
                "wrong_count": wrong_count,
                f"wrong_in_top_{k}": wrong_in_topk,
                "near_miss_rate": near_miss_rate,
            }
        )
    return pd.DataFrame(rows)


def plot_topk_by_genre(table: pd.DataFrame, path: str | Path, k: int = 3) -> plt.Figure:
    """Plot horizontal grouped bars comparing Top-1 and Top-k accuracy per genre."""
    topk_col = f"top_{k}_acc"
    ordered = table.sort_values("top_1_acc", ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars1 = ax.barh(y - height / 2, ordered["top_1_acc"], height=height, label="Top-1", color="#4C78A8")
    barsk = ax.barh(y + height / 2, ordered[topk_col], height=height, label=f"Top-{k}", color="#72B7B2")

    mean_top1 = float(ordered["top_1_acc"].mean()) if len(ordered) else 0.0
    mean_topk = float(ordered[topk_col].mean()) if len(ordered) else 0.0
    ax.axvline(mean_top1, color="#4C78A8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvline(mean_topk, color="#2A7B76", linestyle="--", linewidth=1.0, alpha=0.8)

    for bar in list(bars1) + list(barsk):
        val = bar.get_width()
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)

    ax.set_yticks(y, ordered["genre"])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Accuracy")
    ax.set_title(f"Top-1 vs Top-{k} test accuracy by genre")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig
