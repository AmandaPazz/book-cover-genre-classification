import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.modeling.data import CLASSES, augment_batch, channel_stats, load_split, standardize, to_tensor, to_uint8_tensor
from src.modeling.evaluate import error_gallery, predict_proba
from src.modeling.features import FEATURE_LENGTH, extract_features
from src.modeling.models import build_cnn, build_resnet18, imagenet_transform, set_trainable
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
