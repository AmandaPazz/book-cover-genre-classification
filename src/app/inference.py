"""Unified inference and live Grad-CAM utilities wrapping src/modeling/."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import matplotlib
import numpy as np
import torch
from PIL import Image

from src.modeling.data import CLASSES, standardize, to_tensor, to_uint8_tensor
from src.modeling.evaluate import predict_proba
from src.modeling.explain import FinalModel, grad_cam
from src.modeling.features import extract_features_batch
from src.modeling.models import CANDIDATES, INPUT_SIZE, build_cnn, build_resnet18, imagenet_transform
from src.modeling.utils import get_device


@dataclass
class CandidateBundle:
    candidate: str
    predictor: Callable[[np.ndarray], np.ndarray]
    final_model: FinalModel
    artifact_dir: Path


@dataclass
class PredictionResult:
    candidate: str
    predicted_genre: str
    confidence: float
    probabilities: dict[str, float]
    top_k: list[tuple[str, float]]
    elapsed_ms: float
    gradcam_overlay: Image.Image | None
    gradcam_raw: np.ndarray | None


def _expected_weight_filename(candidate: str) -> str:
    return "model.joblib" if candidate == "features_linear" else "model.pt"


def _read_chosen_candidate(outputs_dir: Path) -> str | None:
    chosen_file = outputs_dir / "final" / "chosen_model.json"
    if chosen_file.is_file():
        payload = json.loads(chosen_file.read_text(encoding="utf-8"))
        return payload.get("candidate")
    return None


def candidate_artifact_dir(outputs_dir: str | Path, candidate: str) -> Path | None:
    """Locate saved weights for a candidate, falling back to final/ for the chosen model."""
    out_dir = Path(outputs_dir)
    weight_name = _expected_weight_filename(candidate)
    direct_dir = out_dir / candidate
    if (direct_dir / weight_name).is_file():
        return direct_dir

    chosen = _read_chosen_candidate(out_dir) or "transfer_resnet18"
    final_dir = out_dir / "final"
    if candidate == chosen and (final_dir / weight_name).is_file():
        return final_dir
    return None


def available_candidates(outputs_dir: str | Path) -> list[str]:
    """Return candidates in standard order whose saved weights exist on disk."""
    out_dir = Path(outputs_dir)
    return [cand for cand in CANDIDATES if candidate_artifact_dir(out_dir, cand) is not None]


def load_candidate_bundle(candidate: str, artifact_dir: str | Path) -> CandidateBundle:
    """Load model weights once and expose both fast probability prediction and Grad-CAM."""
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate!r}; expected one of {CANDIDATES}")

    art_dir = Path(artifact_dir)
    if candidate == "features_linear":
        pipeline = joblib.load(art_dir / "model.joblib")
        final_model = FinalModel(candidate, pipeline)
        predictor = lambda X: pipeline.predict_proba(extract_features_batch(X))
        return CandidateBundle(candidate=candidate, predictor=predictor, final_model=final_model, artifact_dir=art_dir)

    ckpt = torch.load(art_dir / "model.pt", map_location="cpu")
    if candidate == "custom_cnn":
        adaptive_pool = ckpt.get("adaptive_pool")
        model = build_cnn(
            dropout=ckpt["dropout"],
            batch_norm=bool(ckpt.get("batch_norm", False)),
            adaptive_pool=tuple(adaptive_pool) if adaptive_pool is not None else None,
            double_conv=bool(ckpt.get("double_conv", False)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(get_device()).eval()
        mean, std = ckpt["mean"], ckpt["std"]
        if mean.ndim == 1:
            mean = mean.view(1, -1, 1, 1)
        if std.ndim == 1:
            std = std.view(1, -1, 1, 1)
        final_model = FinalModel(candidate, model, mean, std)
        predictor = lambda X: predict_proba(model, standardize(to_tensor(X), mean, std))
        return CandidateBundle(candidate=candidate, predictor=predictor, final_model=final_model, artifact_dir=art_dir)

    model = build_resnet18(pretrained=False, dropout=float(ckpt.get("dropout", 0.0)))
    model.load_state_dict(ckpt["state_dict"])
    model.to(get_device()).eval()
    final_model = FinalModel(candidate, model)
    predictor = lambda X: predict_proba(model, to_uint8_tensor(X), transform=imagenet_transform)
    return CandidateBundle(candidate=candidate, predictor=predictor, final_model=final_model, artifact_dir=art_dir)


def prepare_cover_array(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Convert PIL image to writable NHWC uint8 array resized identically to training/evaluation."""
    resized = image.convert("RGB").resize(size, Image.BILINEAR)
    return np.array(resized, dtype=np.uint8, copy=True)[None, ...]


def blend_gradcam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay a [0, 1] Grad-CAM map onto an RGB PIL image using the jet colormap."""
    rgb = image.convert("RGB")
    cam_2d = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    cam_u8 = np.uint8(cam_2d * 255.0)
    cam_resized = np.asarray(Image.fromarray(cam_u8).resize(rgb.size, Image.BILINEAR), dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps["jet"]
    heat_rgb = (cmap(cam_resized)[..., :3] * 255.0).astype(np.float32)
    base_rgb = np.asarray(rgb, dtype=np.float32)

    a = float(np.clip(alpha, 0.0, 1.0))
    blended = np.clip((1.0 - a) * base_rgb + a * heat_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


def predict_cover(
    image: Image.Image,
    bundle: CandidateBundle,
    with_gradcam: bool = True,
    gradcam_alpha: float = 0.45,
    top_k: int = 3,
    target_class_idx: int | None = None,
) -> PredictionResult:
    """Run genre inference (and optional live Grad-CAM) on a single cover image."""
    t0 = time.perf_counter()
    size = INPUT_SIZE[bundle.candidate]
    batch = prepare_cover_array(image, size)
    probs = bundle.predictor(batch)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    order = np.argsort(-probs, kind="stable")
    k = min(int(top_k), len(CLASSES))
    top_items = [(CLASSES[int(idx)], float(probs[int(idx)])) for idx in order[:k]]
    prob_map = {genre: float(probs[i]) for i, genre in enumerate(CLASSES)}
    pred_idx = int(order[0])

    overlay: Image.Image | None = None
    cam_raw: np.ndarray | None = None
    layer = bundle.final_model.cam_layer()
    if with_gradcam and layer is not None:
        cam_idx = pred_idx if target_class_idx is None else int(target_class_idx)
        x_tensor = bundle.final_model.inputs(batch)
        cam_raw = grad_cam(bundle.final_model.model, layer, x_tensor, class_idx=[cam_idx])[0]
        overlay = blend_gradcam(image, cam_raw, alpha=gradcam_alpha)

    return PredictionResult(
        candidate=bundle.candidate,
        predicted_genre=CLASSES[pred_idx],
        confidence=float(probs[pred_idx]),
        probabilities=prob_map,
        top_k=top_items,
        elapsed_ms=elapsed_ms,
        gradcam_overlay=overlay,
        gradcam_raw=cam_raw,
    )


def compare_candidates(
    image: Image.Image,
    bundles: dict[str, CandidateBundle],
    top_k: int = 3,
) -> list[PredictionResult]:
    """Run all available candidate models on the same cover for side-by-side comparison."""
    results = []
    for candidate in CANDIDATES:
        bundle = bundles.get(candidate)
        if bundle is not None:
            results.append(predict_cover(image, bundle, with_gradcam=False, top_k=top_k))
    return results
