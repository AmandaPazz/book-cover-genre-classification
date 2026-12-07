import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.modeling.data import (
    CLASSES,
    augment_batch,
    augment_batch_medium,
    augment_batch_strong,
    channel_stats,
    load_split,
    standardize,
    to_tensor,
    to_uint8_tensor,
)
from src.modeling.evaluate import error_gallery, plot_confusion_matrix, predict_proba, report, top_k_accuracy
from src.modeling.features import FEATURE_LENGTH, extract_features
from src.modeling.models import build_cnn, build_resnet18, imagenet_transform, load_predictor, set_trainable
from src.modeling.train import train
from src.modeling.utils import set_seed


def _fake_dataset(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i, (label, split) in enumerate([("horror", "train"), ("fantasy", "train"), ("history", "val")]):
        rel = f"images/clean/{i}.jpg"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (180, 120, 3), dtype=np.uint8)).save(tmp_path / rel)
        rows.append({"work_key": f"/works/OL{i}W", "label": label, "split": split, "image_relpath": rel})
    (tmp_path / "processed").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "processed" / "dataset_manifest.csv", index=False)


def test_classes_are_the_nine_genres() -> None:
    assert len(CLASSES) == 9 and "non_fiction" not in CLASSES


def test_load_split_shape_and_labels(tmp_path) -> None:
    _fake_dataset(tmp_path)
    X, y = load_split(tmp_path, "train")
    assert X.shape == (2, 150, 100, 3) and X.dtype == np.uint8
    assert y.tolist() == [CLASSES.index("horror"), CLASSES.index("fantasy")]
    assert to_tensor(X).shape == (2, 3, 150, 100)


def test_features_fixed_length_and_finite() -> None:
    img = np.random.default_rng(1).integers(0, 256, (150, 100, 3), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.shape == (FEATURE_LENGTH,) and np.isfinite(vec).all()
    flat = extract_features(np.full((150, 100, 3), 128, dtype=np.uint8))
    assert flat.shape == (FEATURE_LENGTH,) and np.isfinite(flat).all()


def test_standardize_uses_train_stats() -> None:
    X_train = torch.rand(10, 3, 8, 8) * 2 + 1
    X_val = torch.rand(4, 3, 8, 8)
    mean, std = channel_stats(X_train)
    assert torch.allclose(standardize(X_train, mean, std).mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-5)
    assert torch.allclose(standardize(X_val, mean, std), (X_val - mean) / std)


def test_cnn_forward_shape() -> None:
    assert build_cnn()(torch.zeros(2, 3, 150, 100)).shape == (2, 9)


def test_augment_keeps_shape() -> None:
    xb = torch.rand(4, 3, 150, 100)
    assert augment_batch(xb).shape == xb.shape


def test_resnet_head_only_trainable() -> None:
    model = build_resnet18(pretrained=False)
    set_trainable(model, ("fc",))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["fc.weight", "fc.bias"]
    xb = to_uint8_tensor(np.random.default_rng(2).integers(0, 256, (2, 240, 160, 3), dtype=np.uint8))
    assert xb.dtype == torch.uint8 and xb.shape == (2, 3, 240, 160)
    normalized = imagenet_transform(xb)
    assert normalized.dtype == torch.float32 and normalized.shape == (2, 3, 240, 160)
    assert model(normalized).shape == (2, 9)


def test_train_restores_best_weights() -> None:
    set_seed(0)
    X, y = torch.randn(40, 3, 150, 100), torch.randint(0, 9, (40,))
    X_val, y_val = torch.randn(20, 3, 150, 100), torch.randint(0, 9, (20,))
    model = build_cnn(dropout=0.0)
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

    history = train(model, loader, n_epochs=2, lr=0.01, val_data=(X_val, y_val), device=torch.device("cpu"))

    assert len(history["train_loss"]) == 2 and len(history["val_f1"]) == 2
    assert history["best_val_f1"] == max(history["val_f1"])
    from sklearn.metrics import f1_score

    restored_f1 = f1_score(y_val.numpy(), predict_proba(model, X_val).argmax(1), average="macro")
    assert np.isclose(restored_f1, history["best_val_f1"])


def test_error_gallery_writes_file(tmp_path) -> None:
    images = np.zeros((5, 150, 100, 3), dtype=np.uint8)
    y_true = np.array([0, 1, 2, 3, 4])
    y_pred = np.array([0, 2, 2, 1, 0])
    probs = np.full((5, 9), 1 / 9)
    out = error_gallery(images, y_true, y_pred, probs, n=16, path=tmp_path / "gallery.png")
    assert out.exists() and out.stat().st_size > 0


def test_refined_cnn_has_batch_norm_and_fewer_parameters() -> None:
    base = build_cnn()
    refined = build_cnn(batch_norm=True, adaptive_pool=(2, 2))
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in refined)
    assert any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in refined)
    assert refined(torch.zeros(2, 3, 150, 100)).shape == (2, 9)
    base_params = sum(p.numel() for p in base.parameters())
    refined_params = sum(p.numel() for p in refined.parameters())
    assert refined_params < base_params


def test_resnet18_with_dropout_head_and_load_predictor_roundtrip(tmp_path) -> None:
    model = build_resnet18(pretrained=False, dropout=0.3)
    set_trainable(model, ("fc",))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["fc.1.weight", "fc.1.bias"]

    resnet_dir = tmp_path / "transfer_resnet18"
    resnet_dir.mkdir()
    torch.save({"state_dict": model.state_dict(), "dropout": 0.3}, resnet_dir / "model.pt")
    predict_res = load_predictor("transfer_resnet18", resnet_dir)
    X_res = np.random.default_rng(3).integers(0, 256, (2, 240, 160, 3), dtype=np.uint8)
    probs_res = predict_res(X_res)
    assert probs_res.shape == (2, 9) and np.allclose(probs_res.sum(axis=1), 1.0, atol=1e-5)

    cnn_legacy = build_cnn(dropout=0.5)
    cnn_legacy_dir = tmp_path / "cnn_legacy"
    cnn_legacy_dir.mkdir()
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)
    torch.save({"state_dict": cnn_legacy.state_dict(), "dropout": 0.5, "mean": mean, "std": std}, cnn_legacy_dir / "model.pt")
    probs_legacy = load_predictor("custom_cnn", cnn_legacy_dir)(np.zeros((2, 150, 100, 3), dtype=np.uint8))
    assert probs_legacy.shape == (2, 9)

    cnn_ref = build_cnn(dropout=0.4, batch_norm=True, adaptive_pool=(2, 2))
    cnn_ref_dir = tmp_path / "cnn_refined"
    cnn_ref_dir.mkdir()
    torch.save(
        {
            "state_dict": cnn_ref.state_dict(),
            "dropout": 0.4,
            "batch_norm": True,
            "adaptive_pool": (2, 2),
            "mean": mean,
            "std": std,
        },
        cnn_ref_dir / "model.pt",
    )
    probs_ref = load_predictor("custom_cnn", cnn_ref_dir)(np.zeros((2, 150, 100, 3), dtype=np.uint8))
    assert probs_ref.shape == (2, 9)


def test_augment_strong_keeps_shape_and_modifies_batch() -> None:
    set_seed(0)
    xb = torch.randn(4, 3, 150, 100)
    aug = augment_batch_strong(xb, blur_prob=1.0, erase_prob=1.0)
    assert aug.shape == xb.shape and aug.dtype == xb.dtype
    assert torch.isfinite(aug).all()
    assert not torch.allclose(aug, xb)

    med = augment_batch_medium(xb)
    assert med.shape == xb.shape and med.dtype == xb.dtype and torch.isfinite(med).all()


def test_double_conv_vgglite_cnn_roundtrip(tmp_path) -> None:
    model = build_cnn(dropout=0.3, batch_norm=True, adaptive_pool=(2, 2), double_conv=True)
    conv_layers = [m for m in model if isinstance(m, torch.nn.Conv2d)]
    assert len(conv_layers) == 8
    assert model(torch.zeros(2, 3, 150, 100)).shape == (2, 9)

    model_dir = tmp_path / "vgglite"
    model_dir.mkdir()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dropout": 0.3,
            "batch_norm": True,
            "double_conv": True,
            "adaptive_pool": (2, 2),
            "mean": torch.zeros(1, 3, 1, 1),
            "std": torch.ones(1, 3, 1, 1),
        },
        model_dir / "model.pt",
    )
    probs = load_predictor("custom_cnn", model_dir)(np.zeros((2, 150, 100, 3), dtype=np.uint8))
    assert probs.shape == (2, 9) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_train_adamw_regularization_and_invalid_optimizer() -> None:
    set_seed(0)
    X, y = torch.randn(24, 3, 150, 100), torch.randint(0, 9, (24,))
    X_val, y_val = torch.randn(12, 3, 150, 100), torch.randint(0, 9, (12,))
    model = build_cnn(dropout=0.2, batch_norm=True, adaptive_pool=(2, 2))
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

    history = train(
        model,
        loader,
        n_epochs=2,
        lr=1e-3,
        val_data=(X_val, y_val),
        device=torch.device("cpu"),
        weight_decay=1e-2,
        label_smoothing=0.1,
        optimizer_name="adamw",
        use_cosine_scheduler=True,
    )
    assert len(history["train_loss"]) == 2 and len(history["val_f1"]) == 2

    import pytest

    with pytest.raises(ValueError, match="Unsupported optimizer_name"):
        train(model, loader, n_epochs=1, optimizer_name="rmsprop", device=torch.device("cpu"))


def test_top_k_accuracy_report_and_normalized_confusion_matrix(tmp_path) -> None:
    probs = np.array(
        [
            [0.1, 0.4, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    y_true = np.array([2, 0, 8])
    assert np.isclose(top_k_accuracy(y_true, probs, k=3), 2 / 3)
    res = report(y_true, probs.argmax(axis=1), probs=probs)
    assert np.isclose(res["top_3_accuracy"], 2 / 3)

    fig_path = tmp_path / "cm_norm.png"
    plot_confusion_matrix(res["confusion_matrix"], path=fig_path, normalize=True)
    assert fig_path.exists() and fig_path.stat().st_size > 0
