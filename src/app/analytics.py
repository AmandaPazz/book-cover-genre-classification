"""Read-only analytics helpers loading saved validation, test, and dataset artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.modeling.data import CLASSES
from src.modeling.explain import per_class_topk_table, top_confused_pairs

DATASET_FUNNEL = [
    {"stage": "1. Open Library Raw Works", "count": 22286},
    {"stage": "2. Single-Label Cap (<=1,100/genre)", "count": 9900},
    {"stage": "3. After Image Cleaning & Dedup", "count": 9406},
    {"stage": "4. Final Balanced Dataset", "count": 9234},
]

SPLIT_SUMMARY = [
    {"split": "Train", "total": 6462, "per_genre": 718, "share": "70%"},
    {"split": "Validation", "total": 1386, "per_genre": 154, "share": "15%"},
    {"split": "Test", "total": 1386, "per_genre": 154, "share": "15%"},
]

DISCARD_REASONS = [
    {"reason": "low_resolution", "count": 375},
    {"reason": "invalid_aspect_ratio", "count": 53},
    {"reason": "duplicate_visual_phash", "count": 25},
    {"reason": "monochrome_placeholder", "count": 21},
    {"reason": "low_variance_placeholder", "count": 13},
    {"reason": "duplicate_exact_md5", "count": 5},
    {"reason": "missing_raw_image", "count": 2},
]

# Documented progression across iterative improvements in notebooks 01-03 (final 3 values can be updated from CSV).
BASELINE_EVOLUTION = [
    {"step": "Random Baseline", "family": "Chance", "val_macro_f1": 1.0 / len(CLASSES), "val_accuracy": 1.0 / len(CLASSES)},
    {"step": "1. Hand-Crafted + LogReg", "family": "Linear", "val_macro_f1": 0.2979, "val_accuracy": 0.3009},
    {"step": "2a. Custom CNN V1 (SGD)", "family": "Custom CNN", "val_macro_f1": 0.3210, "val_accuracy": 0.3280},
    {"step": "2b. Custom CNN V2 (BN+Pool)", "family": "Custom CNN", "val_macro_f1": 0.3501, "val_accuracy": 0.3600},
    {"step": "2c. Custom CNN V3 (VGG-lite)", "family": "Custom CNN", "val_macro_f1": 0.4010, "val_accuracy": 0.4019},
    {"step": "3a. ResNet18 V1 (SGD)", "family": "Transfer Learning", "val_macro_f1": 0.4390, "val_accuracy": 0.4400},
    {"step": "3b. ResNet18 V2 (Reg AdamW)", "family": "Transfer Learning", "val_macro_f1": 0.4498, "val_accuracy": 0.4481},
]


def _read_json_if_exists(path: Path) -> dict | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.is_file():
        return pd.read_csv(path)
    return None


def _build_evolution_table(val_comp: pd.DataFrame | None) -> pd.DataFrame:
    rows = [dict(row) for row in BASELINE_EVOLUTION]
    if val_comp is not None and not val_comp.empty:
        lookup = val_comp.set_index("candidate")
        mapping = {
            "features_linear": "1. Hand-Crafted + LogReg",
            "custom_cnn": "2c. Custom CNN V3 (VGG-lite)",
            "transfer_resnet18": "3b. ResNet18 V2 (Reg AdamW)",
        }
        for row in rows:
            for cand, step_label in mapping.items():
                if row["step"] == step_label and cand in lookup.index:
                    row["val_macro_f1"] = float(lookup.loc[cand, "val_macro_f1"])
                    row["val_accuracy"] = float(lookup.loc[cand, "val_accuracy"])
    return pd.DataFrame(rows)


def enrich_predictions(preds_df: pd.DataFrame, classes: list[str] = CLASSES) -> pd.DataFrame:
    """Attach confidence, correctness, and Top-2/Top-3 metadata to test_predictions.csv."""
    df = preds_df.copy()
    prob_cols = [f"prob_{c}" for c in classes]
    probs = df[prob_cols].to_numpy(dtype=np.float64)
    class_idx = {c: i for i, c in enumerate(classes)}

    y_true_idx = df["y_true"].map(class_idx).to_numpy(dtype=np.int64)
    y_pred_idx = df["y_pred"].map(class_idx).to_numpy(dtype=np.int64)

    order = np.argsort(-probs, axis=1, kind="stable")
    df["confidence"] = probs[np.arange(len(df)), y_pred_idx]
    df["correct"] = df["y_true"] == df["y_pred"]
    df["top2_genre"] = [classes[int(r[1])] for r in order]
    df["top2_prob"] = [float(probs[i, int(order[i, 1])]) for i in range(len(df))]
    df["top3_genre"] = [classes[int(r[2])] for r in order]
    df["top3_prob"] = [float(probs[i, int(order[i, 2])]) for i in range(len(df))]
    df["in_top3"] = np.any(order[:, : min(3, len(classes))] == y_true_idx[:, None], axis=1)
    return df


def classification_metrics_table(preds_df: pd.DataFrame, classes: list[str] = CLASSES) -> pd.DataFrame:
    """Compute per-genre precision, recall, F1, Top-3 accuracy, and near-miss recovery."""
    prob_cols = [f"prob_{c}" for c in classes]
    probs = preds_df[prob_cols].to_numpy(dtype=np.float64)
    class_idx = {c: i for i, c in enumerate(classes)}
    y_true = preds_df["y_true"].map(class_idx).to_numpy(dtype=np.int64)
    y_pred = preds_df["y_pred"].map(class_idx).to_numpy(dtype=np.int64)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    topk_df = per_class_topk_table(y_true, probs, classes=classes, k=3).set_index("genre")

    rows = []
    for i, genre in enumerate(classes):
        tk = topk_df.loc[genre]
        rows.append(
            {
                "genre": genre,
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "top_1_acc": float(tk["top_1_acc"]),
                "top_3_acc": float(tk["top_3_acc"]),
                "wrong_count": int(tk["wrong_count"]),
                "wrong_in_top_3": int(tk["wrong_in_top_3"]),
                "near_miss_rate": float(tk["near_miss_rate"]),
                "support": int(sup[i]),
            }
        )
    return pd.DataFrame(rows)


def filter_predictions(
    preds_df: pd.DataFrame,
    true_genre: str = "ALL",
    pred_genre: str = "ALL",
    status: str = "ALL",
    conf_range: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Filter enriched predictions by genres, outcome status, and confidence interval."""
    df = preds_df if "confidence" in preds_df.columns else enrich_predictions(preds_df)
    mask = (df["confidence"] >= float(conf_range[0])) & (df["confidence"] <= float(conf_range[1]))

    if true_genre != "ALL":
        mask &= df["y_true"] == true_genre
    if pred_genre != "ALL":
        mask &= df["y_pred"] == pred_genre

    if status == "ERRORS":
        mask &= ~df["correct"]
    elif status == "CORRECT":
        mask &= df["correct"]
    elif status == "NEAR_MISS":
        mask &= (~df["correct"]) & df["in_top3"]

    return df.loc[mask].sort_values("confidence", ascending=False).reset_index(drop=True)


def load_dashboard_data(outputs_dir: str | Path) -> dict:
    """Load saved validation, test, and error-explanation artifacts for the dashboard."""
    out_dir = Path(outputs_dir)
    final_dir = out_dir / "final"
    explain_dir = final_dir / "explain"

    chosen_payload = _read_json_if_exists(final_dir / "chosen_model.json") or {}
    test_metrics_payload = _read_json_if_exists(final_dir / "test_metrics.json") or {}
    val_comparison = _read_csv_if_exists(final_dir / "validation_comparison.csv")
    raw_preds = _read_csv_if_exists(final_dir / "test_predictions.csv")
    enriched_preds = enrich_predictions(raw_preds) if raw_preds is not None else None

    if enriched_preds is not None:
        class_idx = {c: i for i, c in enumerate(CLASSES)}
        y_t = enriched_preds["y_true"].map(class_idx).to_numpy()
        y_p = enriched_preds["y_pred"].map(class_idx).to_numpy()
        cm = confusion_matrix(y_t, y_p, labels=list(range(len(CLASSES))))
        confused_pairs = top_confused_pairs(cm, classes=CLASSES, k=5)
        per_genre = classification_metrics_table(enriched_preds, classes=CLASSES)
    else:
        cm_raw = test_metrics_payload.get("test", {}).get("confusion_matrix")
        cm = np.asarray(cm_raw, dtype=np.int64) if cm_raw is not None else None
        confused_pairs = _read_csv_if_exists(explain_dir / "confused_pairs.csv")
        per_genre = _read_csv_if_exists(explain_dir / "top1_vs_top3_by_genre.csv")

    return {
        "chosen_model": chosen_payload.get("candidate", test_metrics_payload.get("candidate", "transfer_resnet18")),
        "test_metrics": test_metrics_payload.get("test", {}),
        "validation_comparison": val_comparison,
        "evolution_table": _build_evolution_table(val_comparison),
        "test_predictions": enriched_preds,
        "confusion_matrix": cm,
        "confused_pairs": confused_pairs,
        "per_genre_metrics": per_genre,
        "gallery_images": list_explain_gallery_images(out_dir),
        "versions": _read_json_if_exists(final_dir / "versions.json"),
    }


def resolve_cover_path(data_dir: str | Path | None, image_relpath: str) -> Path | None:
    """Resolve a test cover relative path when the dataset images are extracted locally."""
    if data_dir is None or not image_relpath:
        return None
    full = Path(data_dir) / image_relpath
    return full if full.is_file() else None


def list_explain_gallery_images(outputs_dir: str | Path) -> dict[str, Path]:
    """Locate pre-rendered gallery PNGs under outputs/final/ and outputs/final/explain/."""
    out_dir = Path(outputs_dir)
    final_dir = out_dir / "final"
    explain_dir = final_dir / "explain"
    candidates = {
        "gradcam_errors": explain_dir / "gradcam_errors.png",
        "gradcam_correct": explain_dir / "gradcam_correct.png",
        "most_confident_errors": explain_dir / "most_confident_errors.png",
        "least_confident_correct": explain_dir / "least_confident_correct.png",
        "nearest_train_covers": explain_dir / "nearest_train_covers.png",
        "confidence_histogram": explain_dir / "confidence_histogram.png",
        "top1_vs_top3_by_genre": explain_dir / "top1_vs_top3_by_genre.png",
        "test_confusion_matrix": final_dir / "test_confusion_matrix.png",
        "test_confusion_matrix_normalized": final_dir / "test_confusion_matrix_normalized.png",
        "error_gallery": final_dir / "error_gallery.png",
    }
    for png in sorted(explain_dir.glob("pair_*.png")) if explain_dir.is_dir() else []:
        candidates[png.stem] = png
    return {name: path for name, path in candidates.items() if path.is_file()}
