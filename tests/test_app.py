"""Unit tests for the Book Cover Genre Studio backend modules (CPU-only, offline)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.app import format_genre_label, resolve_project_dirs
from src.app.analytics import classification_metrics_table, filter_predictions, load_dashboard_data
from src.app.bootstrap import ensure_deploy_assets, get_configured_assets_url, normalize_download_url
from src.app.detector import (
    COCO_BOOK_CLASS_ID,
    apply_manual_crop,
    crop_with_margin,
    detect_book_by_contour,
    detect_book_cover,
    draw_detection_box,
    normalize_image_orientation,
)
from src.app.inference import (
    available_candidates,
    blend_gradcam,
    candidate_artifact_dir,
    compare_candidates,
    load_candidate_bundle,
    predict_cover,
    prepare_cover_array,
)
from src.modeling.data import CLASSES
from src.modeling.models import build_cnn, build_resnet18


class _FakeDetector:
    """Deterministic stub mimicking torchvision detection output."""

    def __init__(self, detections: list[dict]):
        self._detections = detections
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._param])

    def __call__(self, _images):
        return self._detections


def _save_synthetic_candidates(outputs_dir: Path) -> None:
    rng = np.random.default_rng(7)
    X_feat = rng.normal(size=(18, 594))
    y_feat = np.tile(np.arange(len(CLASSES)), 2)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=100))
    pipe.fit(X_feat, y_feat)
    lin_dir = outputs_dir / "features_linear"
    lin_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, lin_dir / "model.joblib")

    cnn = build_cnn(dropout=0.3, batch_norm=True, adaptive_pool=(2, 2), double_conv=True)
    cnn_dir = outputs_dir / "custom_cnn"
    cnn_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": cnn.state_dict(),
            "mean": torch.zeros(1, 3, 1, 1),
            "std": torch.ones(1, 3, 1, 1),
            "dropout": 0.3,
            "batch_norm": True,
            "adaptive_pool": (2, 2),
            "double_conv": True,
        },
        cnn_dir / "model.pt",
    )

    resnet = build_resnet18(pretrained=False, dropout=0.3)
    res_dir = outputs_dir / "transfer_resnet18"
    res_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": resnet.state_dict(), "dropout": 0.3}, res_dir / "model.pt")

    final_dir = outputs_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": resnet.state_dict(), "dropout": 0.3}, final_dir / "model.pt")
    (final_dir / "chosen_model.json").write_text(json.dumps({"candidate": "transfer_resnet18"}), encoding="utf-8")


def test_resolve_project_dirs_supports_standard_and_drive_extract(tmp_path):
    assert format_genre_label("comics_graphic_novels", "pt") == "Quadrinhos e Graphic Novels"
    assert format_genre_label("fantasy", "en") == "Fantasy"

    drive_root = tmp_path / "tasi-book-covers-20261208" / "tasi-book-covers"
    (drive_root / "outputs" / "final").mkdir(parents=True)
    (drive_root / "outputs" / "final" / "test_metrics.json").write_text("{}", encoding="utf-8")
    (drive_root / "data" / "images" / "clean").mkdir(parents=True)

    dirs = resolve_project_dirs(tmp_path)
    assert dirs.outputs_dir == drive_root / "outputs"
    assert dirs.data_dir == drive_root / "data"


def test_detector_crop_draw_and_fallback():
    img = Image.new("RGB", (200, 300), color=(40, 80, 120))
    cropped, clamped = crop_with_margin(img, (20, 30, 180, 270), margin_ratio=0.05)
    assert clamped[0] < 20 and clamped[1] < 30 and clamped[2] > 180 and clamped[3] > 270
    assert cropped.size == (clamped[2] - clamped[0], clamped[3] - clamped[1])

    boxed = draw_detection_box(img, clamped, "book 92%")
    assert boxed.size == img.size

    hit_detector = _FakeDetector(
        [
            {
                "labels": torch.tensor([1, COCO_BOOK_CLASS_ID, COCO_BOOK_CLASS_ID]),
                "scores": torch.tensor([0.99, 0.90, 0.72]),
                # Tiny background book (higher raw score) vs prominent foreground book
                "boxes": torch.tensor([[0.0, 0.0, 50.0, 50.0], [5.0, 5.0, 45.0, 65.0], [20.0, 30.0, 180.0, 270.0]]),
            }
        ]
    )
    res_hit = detect_book_cover(img, detector=hit_detector, score_threshold=0.5, use_contour_fallback=False)
    assert res_hit.found is True
    assert res_hit.method == "coco"
    assert abs(res_hit.score - 0.72) < 1e-6
    assert res_hit.box is not None

    miss_detector = _FakeDetector(
        [
            {
                "labels": torch.tensor([1, COCO_BOOK_CLASS_ID]),
                "scores": torch.tensor([0.95, 0.15]),
                "boxes": torch.tensor([[0.0, 0.0, 50.0, 50.0], [10.0, 10.0, 90.0, 150.0]]),
            }
        ]
    )
    res_miss = detect_book_cover(img, detector=miss_detector, score_threshold=0.5, use_contour_fallback=False)
    assert res_miss.found is False
    assert res_miss.method == "none"
    assert res_miss.box is None
    assert res_miss.cropped.size == img.size


def test_exif_orientation_and_manual_crop():
    # Save a 300x200 landscape JPEG tagged with EXIF Orientation=6 (90 deg CW -> should become 200x300 portrait).
    raw_img = Image.new("RGB", (300, 200), color=(180, 60, 40))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    reopened = Image.open(buf)
    assert reopened.size == (300, 200)
    fixed = normalize_image_orientation(reopened)
    assert fixed.size == (200, 300)

    manual = apply_manual_crop(fixed, left_pct=10, right_pct=10, top_pct=5, bottom_pct=15)
    assert manual.found is True
    assert manual.method == "manual"
    assert manual.score == 1.0
    assert manual.cropped.size == (160, 240)
    assert manual.annotated.size == fixed.size


def test_contour_fallback_finds_book_on_desk_and_skips_clean_cover():
    # Build a synthetic desk photo (480x640) with a rich dark book cover centered inside (200x300).
    desk = np.full((640, 480, 3), (228, 218, 202), dtype=np.uint8)
    rng = np.random.default_rng(42)
    # Subtle wood grain variation
    desk = np.clip(desk.astype(np.int16) + rng.integers(-6, 7, size=desk.shape), 0, 255).astype(np.uint8)
    # Paste a high-contrast portrait book cover at x=[140:340], y=[160:460]
    desk[160:460, 140:340] = (28, 45, 92)
    desk[185:225, 165:315] = (235, 195, 75)  # title band
    desk[260:410, 180:300] = (170, 50, 45)   # cover illustration block
    desk_img = Image.fromarray(desk)

    miss_detector = _FakeDetector(
        [{"labels": torch.tensor([]), "scores": torch.tensor([]), "boxes": torch.zeros((0, 4))}]
    )
    res = detect_book_cover(desk_img, detector=miss_detector, score_threshold=0.25, use_contour_fallback=True)
    assert res.found is True
    assert res.method == "contour"
    assert res.box is not None
    x1, y1, x2, y2 = res.box
    # Verify detected box closely covers the pasted 200x300 book region
    assert 115 <= x1 <= 155 and 325 <= x2 <= 365
    assert 135 <= y1 <= 175 and 445 <= y2 <= 485

    # A full-bleed digital cover without a surrounding desk should NOT be cropped by contour fallback.
    full_bleed = Image.fromarray(rng.integers(20, 235, size=(300, 200, 3), dtype=np.uint8))
    res_clean = detect_book_by_contour(full_bleed)
    assert res_clean.found is False
    assert res_clean.method == "none"


def test_inference_and_gradcam_across_all_candidates(tmp_path):
    outputs_dir = tmp_path / "outputs"
    _save_synthetic_candidates(outputs_dir)

    cands = available_candidates(outputs_dir)
    assert cands == ["features_linear", "custom_cnn", "transfer_resnet18"]
    assert candidate_artifact_dir(outputs_dir, "transfer_resnet18") == outputs_dir / "transfer_resnet18"

    cover = Image.fromarray(np.random.default_rng(1).integers(0, 255, (180, 120, 3), dtype=np.uint8))
    arr = prepare_cover_array(cover, (100, 150))
    assert arr.shape == (1, 150, 100, 3)

    overlay = blend_gradcam(cover, np.linspace(0, 1, 20, dtype=np.float32).reshape(5, 4), alpha=0.5)
    assert overlay.size == cover.size

    bundles = {c: load_candidate_bundle(c, candidate_artifact_dir(outputs_dir, c)) for c in cands}

    res_lin = predict_cover(cover, bundles["features_linear"], with_gradcam=True)
    assert res_lin.gradcam_overlay is None
    assert abs(sum(res_lin.probabilities.values()) - 1.0) < 1e-4

    res_cnn = predict_cover(cover, bundles["custom_cnn"], with_gradcam=True)
    assert res_cnn.gradcam_overlay is not None
    assert res_cnn.gradcam_overlay.size == cover.size

    res_rn = predict_cover(cover, bundles["transfer_resnet18"], with_gradcam=True)
    assert res_rn.gradcam_overlay is not None
    assert len(res_rn.top_k) == 3

    comp = compare_candidates(cover, bundles, top_k=3)
    assert [item.candidate for item in comp] == cands


def test_analytics_dashboard_and_filters(tmp_path):
    out_dir = tmp_path / "outputs"
    final_dir = out_dir / "final"
    explain_dir = final_dir / "explain"
    explain_dir.mkdir(parents=True)

    (final_dir / "chosen_model.json").write_text(json.dumps({"candidate": "transfer_resnet18"}), encoding="utf-8")
    (final_dir / "test_metrics.json").write_text(
        json.dumps({"candidate": "transfer_resnet18", "test": {"accuracy": 0.44, "macro_f1": 0.44, "top_3_accuracy": 0.75}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"candidate": "transfer_resnet18", "val_macro_f1": 0.4498, "val_accuracy": 0.4481},
            {"candidate": "custom_cnn", "val_macro_f1": 0.4010, "val_accuracy": 0.4019},
            {"candidate": "features_linear", "val_macro_f1": 0.2979, "val_accuracy": 0.3009},
        ]
    ).to_csv(final_dir / "validation_comparison.csv", index=False)

    rows = []
    for i, genre in enumerate(CLASSES):
        probs = np.full(len(CLASSES), 0.05)
        probs[i] = 0.55
        probs[(i + 1) % len(CLASSES)] = 0.15
        probs = probs / probs.sum()
        row = {"image_relpath": f"images/clean/00/{i}.jpg", "y_true": genre, "y_pred": genre}
        for c, p in zip(CLASSES, probs):
            row[f"prob_{c}"] = float(p)
        rows.append(row)

    # Add one near-miss error: true=horror, pred=fantasy (0.50), 2nd=horror (0.30)
    err_probs = np.full(len(CLASSES), 0.02)
    err_probs[CLASSES.index("fantasy")] = 0.50
    err_probs[CLASSES.index("horror")] = 0.30
    err_probs = err_probs / err_probs.sum()
    err_row = {"image_relpath": "images/clean/00/err.jpg", "y_true": "horror", "y_pred": "fantasy"}
    for c, p in zip(CLASSES, err_probs):
        err_row[f"prob_{c}"] = float(p)
    rows.append(err_row)

    preds_df = pd.DataFrame(rows)
    preds_df.to_csv(final_dir / "test_predictions.csv", index=False)

    dash = load_dashboard_data(out_dir)
    assert dash["chosen_model"] == "transfer_resnet18"
    assert dash["confusion_matrix"].shape == (9, 9)
    assert dash["confused_pairs"].iloc[0]["true"] == "horror"
    assert dash["confused_pairs"].iloc[0]["predicted"] == "fantasy"

    metrics_tbl = classification_metrics_table(dash["test_predictions"])
    assert len(metrics_tbl) == len(CLASSES)
    assert (metrics_tbl["top_3_acc"] >= metrics_tbl["top_1_acc"]).all()

    near_misses = filter_predictions(dash["test_predictions"], status="NEAR_MISS")
    assert len(near_misses) == 1
    assert near_misses.iloc[0]["y_true"] == "horror"


def test_bootstrap_url_normalization_and_local_noop(tmp_path):
    drive_url = "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing"
    norm = normalize_download_url(drive_url)
    assert "drive.usercontent.google.com/download?id=1AbCdEfGhIjKlMnOp" in norm
    assert normalize_download_url("https://example.com/deploy_assets.zip") == "https://example.com/deploy_assets.zip"

    assert get_configured_assets_url({"ASSETS_URL": " https://example.com/a.zip "}) == "https://example.com/a.zip"
    assert ensure_deploy_assets(tmp_path, assets_url=None) is False

    (tmp_path / "outputs" / "final").mkdir(parents=True)
    (tmp_path / "outputs" / "final" / "test_metrics.json").write_text("{}", encoding="utf-8")
    assert ensure_deploy_assets(tmp_path, assets_url=None) is True
