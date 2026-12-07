"""Metrics and figures: accuracy, macro-F1, per-class recall, confusion matrix, curves, error gallery."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from torch import nn

from src.modeling.data import CLASSES
from src.modeling.train import Transform, predict_logits


def predict_proba(model: nn.Module, X: torch.Tensor, transform: Transform | None = None) -> np.ndarray:
    return torch.softmax(predict_logits(model, X, transform=transform), dim=1).numpy()


def predictions_table(image_relpaths, y_true, probs: np.ndarray, classes: list[str] = CLASSES) -> pd.DataFrame:
    """One row per cover: true and predicted genre plus a prob_<genre> column per class."""
    table = pd.DataFrame({
        "image_relpath": list(image_relpaths),
        "y_true": [classes[i] for i in y_true],
        "y_pred": [classes[i] for i in probs.argmax(axis=1)],
    })
    for k, genre in enumerate(classes):
        table[f"prob_{genre}"] = probs[:, k]
    return table


def top_k_accuracy(y_true, probs: np.ndarray, k: int = 3) -> float:
    """Fraction of samples where the true label is among the k highest-probability predictions."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    k = min(int(k), probs.shape[1])
    top_k_preds = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float(np.any(top_k_preds == y_true[:, None], axis=1).mean())


def report(
    y_true,
    y_pred,
    classes: list[str] = CLASSES,
    probs: np.ndarray | None = None,
    top_k: int = 3,
) -> dict:
    """Print the course metrics and return them as a JSON-serializable dict."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(classes)))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    out = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
        "confusion_matrix": cm.tolist(),
    }
    if probs is not None:
        topk_acc = top_k_accuracy(y_true, probs, k=top_k)
        print(f"Top-{top_k} Accuracy: {topk_acc:.4f}")
        out[f"top_{top_k}_accuracy"] = topk_acc
    print(classification_report(y_true, y_pred, labels=labels, target_names=classes, zero_division=0))
    print(cm)
    return out


def evaluate(model: nn.Module, X: torch.Tensor, y, transform: Transform | None = None) -> dict:
    probs = predict_proba(model, X, transform=transform)
    return report(np.asarray(y), probs.argmax(axis=1), probs=probs)


def _save(fig: plt.Figure, path: str | Path | None) -> None:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")


def plot_confusion_matrix(
    cm,
    classes: list[str] = CLASSES,
    path=None,
    title: str = "Confusion matrix",
    normalize: bool = False,
) -> plt.Figure:
    cm = np.asarray(cm, dtype=float if normalize else int)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1.0)
        cm = cm / row_sums
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues", vmin=0.0 if normalize else None, vmax=1.0 if normalize else None)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = 0.5 if normalize else (cm.max() / 2 if cm.size else 0)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm[i, j]:.2f}" if normalize else str(int(cm[i, j]))
            ax.text(j, i, text, ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    _save(fig, path)
    return fig


def plot_history(history: dict, path=None, title: str = "") -> plt.Figure:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["train_loss"], label="train loss")
    if history["val_loss"]:
        ax1.plot(epochs, history["val_loss"], label="val loss")
        ax2.plot(epochs, history["val_acc"], label="val accuracy")
        ax2.plot(epochs, history["val_f1"], label="val macro-F1")
    for ax in (ax1, ax2):
        if history.get("best_epoch"):
            ax.axvline(history["best_epoch"], color="gray", linestyle="--", label="best epoch")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    _save(fig, path)
    return fig


def error_gallery(
    images: np.ndarray,
    y_true,
    y_pred,
    probs: np.ndarray,
    n: int = 16,
    path: str | Path = "error_gallery.png",
    classes: list[str] = CLASSES,
) -> Path:
    """Save a grid of misclassified images, most confident mistakes first."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = np.where(y_true != y_pred)[0]
    confidence = probs[np.arange(len(y_pred)), y_pred]
    wrong = wrong[np.argsort(-confidence[wrong])][:n]

    cols = 4
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 3.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(images[i])
        ax.set_title(f"true: {classes[y_true[i]]}\npred: {classes[y_pred[i]]} ({confidence[i]:.2f})", fontsize=8)
    if len(wrong) == 0:
        axes[0, 0].text(0.5, 0.5, "No errors", ha="center", va="center")
    path = Path(path)
    _save(fig, path)
    plt.close(fig)
    return path


@torch.no_grad()
def plot_feature_maps(layers: nn.Module, x: torch.Tensor, n: int = 16, path=None, title: str = "") -> plt.Figure:
    """Show the first n channels that `layers` produces for one image x (C, H, W)."""
    device = next(layers.parameters()).device
    layers.eval()
    maps = layers(x.unsqueeze(0).to(device))[0].cpu()
    cols = 8
    rows = int(np.ceil(min(n, maps.shape[0]) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 2.2), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k < min(n, maps.shape[0]):
            ax.imshow(maps[k], cmap="viridis")
            ax.set_title(str(k), fontsize=7)
    fig.suptitle(title)
    _save(fig, path)
    return fig
