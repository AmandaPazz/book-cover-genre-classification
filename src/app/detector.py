"""Hybrid book cover detector for real-world photos (EXIF + COCO Faster R-CNN + CV contour + manual crop)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from skimage import color, feature, filters, measure, morphology
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from src.modeling.utils import get_device

COCO_BOOK_CLASS_ID = 84
DEFAULT_SCORE_THRESHOLD = 0.25
DEFAULT_MARGIN_RATIO = 0.03
DETECTOR_MAX_SIDE = 1024
CONTOUR_MAX_SIDE = 480
MIN_COCO_AREA_RATIO = 0.03


@dataclass
class DetectionResult:
    found: bool
    box: tuple[int, int, int, int] | None
    score: float
    cropped: Image.Image
    annotated: Image.Image
    method: str = "none"  # "coco", "contour", "manual", or "none"


def normalize_image_orientation(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation metadata (crucial for smartphone photos) and convert to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


def load_book_detector(device: torch.device | None = None) -> torch.nn.Module:
    """Load the pretrained COCO Faster R-CNN MobileNetV3-Large FPN detector."""
    target_device = device if device is not None else get_device()
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval().to(target_device)
    return model


def crop_with_margin(
    image: Image.Image,
    box: tuple[float, float, float, float],
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop a PIL image around `box = (x1, y1, x2, y2)` with a relative safety margin."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * max(0.0, float(margin_ratio))
    pad_y = bh * max(0.0, float(margin_ratio))

    ix1 = max(0, min(w - 1, int(round(x1 - pad_x))))
    iy1 = max(0, min(h - 1, int(round(y1 - pad_y))))
    ix2 = max(ix1 + 1, min(w, int(round(x2 + pad_x))))
    iy2 = max(iy1 + 1, min(h, int(round(y2 + pad_y))))
    clamped = (ix1, iy1, ix2, iy2)
    return rgb.crop(clamped), clamped


def draw_detection_box(
    image: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    color_hex: str = "#C2410C",
) -> Image.Image:
    """Draw a crisp bounding box and caption without mutating the source image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = box
    stroke = max(2, min(canvas.size) // 130)
    draw.rectangle([x1, y1, x2, y2], outline=color_hex, width=stroke)

    text_pad = 5
    text_w = max(72, len(label) * 7 + 2 * text_pad)
    text_h = 20
    badge_top = max(0, y1 - text_h)
    draw.rectangle([x1, badge_top, min(canvas.width, x1 + text_w), badge_top + text_h], fill=color_hex)
    draw.text((x1 + text_pad, badge_top + 4), label, fill="#FFFFFF")
    return canvas


def _resize_for_work(rgb: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_side:
        return rgb, 1.0
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return rgb.resize(new_size, Image.BILINEAR), scale


def _image_to_unit_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _score_contour_region(
    bbox: tuple[int, int, int, int],
    region_area: float,
    img_h: int,
    img_w: int,
) -> float:
    """Score a candidate foreground component for plausibility as a photographed book cover."""
    minr, minc, maxr, maxc = bbox
    bh = max(1, maxr - minr)
    bw = max(1, maxc - minc)
    bbox_area = float(bw * bh)
    img_area = float(img_h * img_w)
    area_ratio = bbox_area / img_area

    # Reject tiny noise and near-full-frame boxes (already-cropped digital covers).
    if area_ratio < 0.08 or area_ratio > 0.88:
        return 0.0

    # Reject boxes touching 3 or more outer borders (typical of full-bleed catalog covers).
    margin_r = max(2, int(img_h * 0.02))
    margin_c = max(2, int(img_w * 0.02))
    touches = int(minr <= margin_r) + int(maxr >= img_h - margin_r) + int(minc <= margin_c) + int(maxc >= img_w - margin_c)
    if touches >= 3:
        return 0.0

    aspect = bw / float(bh)
    if aspect < 0.40 or aspect > 1.15:
        return 0.0

    extent = float(region_area) / bbox_area
    if extent < 0.55:
        return 0.0

    # Book covers are typically ~2:3 portrait (~0.67).
    aspect_score = max(0.0, 1.0 - abs(aspect - 0.67) / 0.48)
    extent_score = min(1.0, (extent - 0.45) / 0.50)

    cy = ((minr + maxr) / 2.0) / img_h
    cx = ((minc + maxc) / 2.0) / img_w
    dist_center = float(np.hypot(cx - 0.5, cy - 0.5))
    center_score = max(0.0, 1.0 - dist_center / 0.55)

    # Prefer substantial foreground objects (20%-65% of photo area).
    area_score = min(1.0, area_ratio / 0.25) if area_ratio < 0.25 else max(0.35, 1.0 - max(0.0, area_ratio - 0.65) / 0.30)

    return 0.35 * extent_score + 0.30 * aspect_score + 0.20 * center_score + 0.15 * area_score


def _candidate_masks(rgb_work: Image.Image) -> list[np.ndarray]:
    arr = np.asarray(rgb_work, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    masks: list[np.ndarray] = []

    # Cue A: CIE Lab color distance from the photo's 4 outer border strips.
    lab = color.rgb2lab(arr)
    strip_h = max(4, int(h * 0.07))
    strip_w = max(4, int(w * 0.07))
    edge_medians = np.stack(
        [
            np.median(lab[:strip_h, :, :].reshape(-1, 3), axis=0),
            np.median(lab[-strip_h:, :, :].reshape(-1, 3), axis=0),
            np.median(lab[:, :strip_w, :].reshape(-1, 3), axis=0),
            np.median(lab[:, -strip_w:, :].reshape(-1, 3), axis=0),
        ],
        axis=0,
    )
    dists = np.linalg.norm(lab[:, :, None, :] - edge_medians[None, None, :, :], axis=-1)
    min_dist = dists.min(axis=-1)
    try:
        otsu = float(filters.threshold_otsu(min_dist))
    except ValueError:
        otsu = 12.0
    thresh = max(10.0, otsu)
    mask_lab = min_dist >= thresh
    mask_lab = morphology.closing(mask_lab, morphology.disk(5))
    mask_lab = ndimage.binary_fill_holes(mask_lab)
    mask_lab = morphology.opening(mask_lab, morphology.disk(3))
    masks.append(mask_lab)

    # Cue B: Strong edges (Canny) closed and hole-filled for low color-contrast desks.
    gray = color.rgb2gray(arr)
    edges = feature.canny(gray, sigma=1.8)
    edges_closed = morphology.closing(edges, morphology.disk(6))
    mask_edge = ndimage.binary_fill_holes(edges_closed)
    mask_edge = morphology.opening(mask_edge, morphology.disk(4))
    masks.append(mask_edge)

    return masks


def detect_book_by_contour(
    image: Image.Image,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    min_quality: float = 0.50,
) -> DetectionResult:
    """Classical CV fallback isolating a rectangular book cover against a surrounding background."""
    rgb = normalize_image_orientation(image)
    work_img, scale = _resize_for_work(rgb, CONTOUR_MAX_SIDE)
    w_work, h_work = work_img.size

    best_score = 0.0
    best_bbox: tuple[int, int, int, int] | None = None

    for mask in _candidate_masks(work_img):
        labeled = measure.label(mask)
        for region in measure.regionprops(labeled):
            score = _score_contour_region(region.bbox, region.area, h_work, w_work)
            if score > best_score:
                best_score = score
                best_bbox = region.bbox

    if best_bbox is None or best_score < float(min_quality):
        return DetectionResult(found=False, box=None, score=0.0, cropped=rgb, annotated=rgb, method="none")

    minr, minc, maxr, maxc = best_bbox
    inv = 1.0 / scale
    orig_box = (minc * inv, minr * inv, maxc * inv, maxr * inv)
    cropped, clamped = crop_with_margin(rgb, orig_box, margin_ratio=margin_ratio)
    annotated = draw_detection_box(rgb, clamped, label=f"contour {best_score:.0%}", color_hex="#008A7B")
    return DetectionResult(
        found=True,
        box=clamped,
        score=float(best_score),
        cropped=cropped,
        annotated=annotated,
        method="contour",
    )


def apply_manual_crop(
    image: Image.Image,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
) -> DetectionResult:
    """Apply user-controlled percentage margin trims for deterministic manual cover cropping."""
    rgb = normalize_image_orientation(image)
    w, h = rgb.size
    lp = max(0.0, min(45.0, float(left_pct))) / 100.0
    rp = max(0.0, min(45.0, float(right_pct))) / 100.0
    tp = max(0.0, min(45.0, float(top_pct))) / 100.0
    bp = max(0.0, min(45.0, float(bottom_pct))) / 100.0

    x1 = int(round(w * lp))
    x2 = max(x1 + 1, int(round(w * (1.0 - rp))))
    y1 = int(round(h * tp))
    y2 = max(y1 + 1, int(round(h * (1.0 - bp))))
    box = (x1, y1, min(w, x2), min(h, y2))

    cropped = rgb.crop(box)
    annotated = draw_detection_box(rgb, box, label="manual crop", color_hex="#5B5BD6")
    return DetectionResult(
        found=True,
        box=box,
        score=1.0,
        cropped=cropped,
        annotated=annotated,
        method="manual",
    )


@torch.no_grad()
def detect_book_cover(
    image: Image.Image,
    detector: torch.nn.Module | None = None,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    use_contour_fallback: bool = True,
) -> DetectionResult:
    """Detect a book cover using COCO Faster R-CNN first, with optional classical CV contour fallback."""
    rgb = normalize_image_orientation(image)
    work_img, scale = _resize_for_work(rgb, DETECTOR_MAX_SIDE)
    w_work, h_work = work_img.size
    work_area = float(w_work * h_work)

    model = detector if detector is not None else load_book_detector()
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    tensor = _image_to_unit_tensor(work_img).to(device)
    outputs = model([tensor])

    best_idx = -1
    best_rank = -1.0
    best_score = 0.0
    boxes = None

    if outputs:
        pred = outputs[0]
        labels = pred["labels"].detach().cpu().numpy()
        scores = pred["scores"].detach().cpu().numpy()
        boxes = pred["boxes"].detach().cpu().numpy()

        for idx, (cls_id, score, box) in enumerate(zip(labels, scores, boxes)):
            s = float(score)
            if int(cls_id) != COCO_BOOK_CLASS_ID or s < float(score_threshold):
                continue
            bw = max(0.0, float(box[2] - box[0]))
            bh = max(0.0, float(box[3] - box[1]))
            area_ratio = (bw * bh) / max(1.0, work_area)
            if area_ratio < MIN_COCO_AREA_RATIO:
                continue
            # Prefer prominent foreground books over tiny background shelf detections.
            rank = s * float(np.sqrt(area_ratio))
            if rank > best_rank:
                best_rank = rank
                best_score = s
                best_idx = idx

    if best_idx >= 0 and boxes is not None:
        inv = 1.0 / scale
        raw_box = tuple(float(v) * inv for v in boxes[best_idx])
        cropped, clamped_box = crop_with_margin(rgb, raw_box, margin_ratio=margin_ratio)
        annotated = draw_detection_box(rgb, clamped_box, label=f"COCO book {best_score:.0%}")
        return DetectionResult(
            found=True,
            box=clamped_box,
            score=best_score,
            cropped=cropped,
            annotated=annotated,
            method="coco",
        )

    if use_contour_fallback:
        return detect_book_by_contour(rgb, margin_ratio=margin_ratio)

    return DetectionResult(found=False, box=None, score=0.0, cropped=rgb, annotated=rgb, method="none")
