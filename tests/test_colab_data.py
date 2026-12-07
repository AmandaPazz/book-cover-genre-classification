import shutil

import numpy as np
import pandas as pd
import pytest

from src.modeling.evaluate import predictions_table
from src.utils import colab_data
from src.utils.colab_data import build_zip, missing_images, prepare_local_data


def _fake_dataset(root, relpaths=("images/clean/a.jpg", "images/clean/b.jpg"), write=("images/clean/a.jpg", "images/clean/b.jpg")):
    (root / "processed").mkdir(parents=True)
    pd.DataFrame({"image_relpath": list(relpaths)}).to_csv(root / "processed" / "dataset_manifest.csv", index=False)
    for rel in write:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"jpg")


def test_missing_images(tmp_path) -> None:
    _fake_dataset(tmp_path, write=("images/clean/a.jpg",))
    assert missing_images(tmp_path) == ["images/clean/b.jpg"]


def test_prepare_uses_zip_when_present(tmp_path) -> None:
    _fake_dataset(tmp_path / "built")
    zip_path = build_zip(tmp_path / "built", tmp_path / "drive" / "data.zip")

    assert prepare_local_data(tmp_path / "no_drive_dir", tmp_path / "local", zip_path) == "zip"
    assert missing_images(tmp_path / "local") == []


def test_prepare_falls_back_to_rsync_without_zip(tmp_path, monkeypatch) -> None:
    _fake_dataset(tmp_path / "drive")
    monkeypatch.setattr(colab_data, "_rsync", lambda src, dst: shutil.copytree(src, dst, dirs_exist_ok=True))

    assert prepare_local_data(tmp_path / "drive", tmp_path / "local", tmp_path / "missing.zip") == "rsync"
    assert missing_images(tmp_path / "local") == []


def test_prepare_raises_on_missing_images(tmp_path, monkeypatch) -> None:
    _fake_dataset(tmp_path / "drive", write=("images/clean/a.jpg",))
    monkeypatch.setattr(colab_data, "_rsync", lambda src, dst: shutil.copytree(src, dst, dirs_exist_ok=True))

    with pytest.raises(FileNotFoundError, match="1 images listed"):
        prepare_local_data(tmp_path / "drive", tmp_path / "local", tmp_path / "missing.zip")


def test_predictions_table_has_one_probability_column_per_class() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    table = predictions_table(["x.jpg", "y.jpg"], [0, 1], probs, classes=["a", "b", "c"])
    assert list(table.columns) == ["image_relpath", "y_true", "y_pred", "prob_a", "prob_b", "prob_c"]
    assert table["y_true"].tolist() == ["a", "b"] and table["y_pred"].tolist() == ["a", "c"]
    assert np.allclose(table[["prob_a", "prob_b", "prob_c"]].to_numpy(), probs)
