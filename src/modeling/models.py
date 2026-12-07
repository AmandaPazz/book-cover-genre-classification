"""The two neural candidates and a loader that turns any saved candidate into a predict function."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.modeling.data import CLASSES, standardize, to_tensor, to_uint8_tensor
from src.modeling.evaluate import predict_proba
from src.modeling.features import extract_features_batch
from src.modeling.utils import get_device

CANDIDATES = ("features_linear", "custom_cnn", "transfer_resnet18")

# (width, height) each candidate loads covers at, all with the 2:3 book ratio.
INPUT_SIZE = {
    "features_linear": (100, 150),
    "custom_cnn": (100, 150),
    "transfer_resnet18": (160, 240),
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_cnn(
    n_classes: int = len(CLASSES),
    dropout: float = 0.5,
    input_shape=(3, 150, 100),
    batch_norm: bool = False,
    adaptive_pool: tuple[int, int] | None = None,
    double_conv: bool = False,
) -> nn.Sequential:
    """Four convolutional stages (32, 64, 128, 256 filters) and a dense head, as one nn.Sequential."""
    conv = []
    in_ch = input_shape[0]
    convs_per_block = 2 if double_conv else 1
    for out_ch in (32, 64, 128, 256):
        for _ in range(convs_per_block):
            conv.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not batch_norm))
            if batch_norm:
                conv.append(nn.BatchNorm2d(out_ch))
            conv.append(nn.ReLU())
            in_ch = out_ch
        conv.append(nn.MaxPool2d(2))

    spatial = [*conv]
    if adaptive_pool is not None:
        spatial.append(nn.AdaptiveAvgPool2d(adaptive_pool))

    # Flatten size from a dummy forward pass, so the input size or pooling can change without editing this.
    with torch.no_grad():
        n_flat = nn.Sequential(*spatial, nn.Flatten())(torch.zeros(1, *input_shape)).shape[1]
    return nn.Sequential(
        *spatial,
        nn.Flatten(),
        nn.Linear(n_flat, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, n_classes),
    )


def build_resnet18(n_classes: int = len(CLASSES), pretrained: bool = True, dropout: float = 0.0) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.fc.in_features
    if dropout > 0.0:
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, n_classes))
    else:
        model.fc = nn.Linear(in_features, n_classes)
    return model


def set_trainable(model: nn.Module, prefixes: tuple[str, ...]) -> None:
    """Only parameters whose name starts with one of the prefixes get gradients (e.g. ("fc",))."""
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(prefixes)


def imagenet_transform(xb: torch.Tensor) -> torch.Tensor:
    """uint8 batch (on the device) -> float normalized with ImageNet statistics, same spatial size.

    The pretrained filters were learned on inputs normalized with ImageNet mean/std, so we feed them
    that scale instead of our own train-set standardization. No resize: ResNet18 ends with adaptive
    average pooling, so 160x240 covers work without stretching them to a square.
    """
    xb = xb.float() / 255.0
    return (xb - IMAGENET_MEAN.to(xb.device)) / IMAGENET_STD.to(xb.device)


def load_predictor(name: str, candidate_dir: str | Path) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function mapping NHWC uint8 images (loaded at INPUT_SIZE[name]) to class probabilities."""
    candidate_dir = Path(candidate_dir)
    if name == "features_linear":
        pipeline = joblib.load(candidate_dir / "model.joblib")
        return lambda X: pipeline.predict_proba(extract_features_batch(X))

    ckpt = torch.load(candidate_dir / "model.pt", map_location="cpu")
    if name == "custom_cnn":
        adaptive_pool = ckpt.get("adaptive_pool")
        model = build_cnn(
            dropout=ckpt["dropout"],
            batch_norm=bool(ckpt.get("batch_norm", False)),
            adaptive_pool=tuple(adaptive_pool) if adaptive_pool is not None else None,
            double_conv=bool(ckpt.get("double_conv", False)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(get_device())
        return lambda X: predict_proba(model, standardize(to_tensor(X), ckpt["mean"], ckpt["std"]))
    if name == "transfer_resnet18":
        model = build_resnet18(pretrained=False, dropout=float(ckpt.get("dropout", 0.0)))
        model.load_state_dict(ckpt["state_dict"])
        model.to(get_device())
        return lambda X: predict_proba(model, to_uint8_tensor(X), transform=imagenet_transform)
    raise ValueError(f"Unknown candidate {name!r}; expected one of {CANDIDATES}")
