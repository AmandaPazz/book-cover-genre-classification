import numpy as np
import torch

from src.modeling.explain import (
    grad_cam,
    load_final_model,
    nearest_neighbors,
    per_class_topk_table,
    plot_topk_by_genre,
    top_confused_pairs,
)
from src.modeling.models import build_cnn, build_resnet18


def test_grad_cam_cnn_shape_and_range() -> None:
    torch.manual_seed(0)
    model = build_cnn()
    last_conv = [m for m in model if isinstance(m, torch.nn.Conv2d)][-1]
    cams = grad_cam(model, last_conv, torch.randn(3, 3, 150, 100))
    assert cams.shape == (3, 150, 100)
    assert cams.min() >= 0 and cams.max() <= 1


def test_top_confused_pairs() -> None:
    cm = [[5, 3, 0], [1, 7, 4], [0, 2, 9]]
    pairs = top_confused_pairs(cm, classes=["a", "b", "c"], k=2)
    assert pairs.to_dict("records") == [
        {"true": "b", "predicted": "c", "count": 4},
        {"true": "a", "predicted": "b", "count": 3},
    ]


def test_nearest_neighbors_cosine() -> None:
    reference = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [-1.0, 0.0]])
    query = np.array([[2.0, 0.1], [0.1, 3.0]])
    assert nearest_neighbors(query, reference, k=2).tolist() == [[0, 2], [1, 2]]


def test_grad_cam_and_load_final_model_refined_variants(tmp_path) -> None:
    torch.manual_seed(0)
    cnn = build_cnn(dropout=0.4, batch_norm=True, adaptive_pool=(2, 2))
    cnn_dir = tmp_path / "cnn_final"
    cnn_dir.mkdir()
    torch.save(
        {
            "state_dict": cnn.state_dict(),
            "dropout": 0.4,
            "batch_norm": True,
            "adaptive_pool": (2, 2),
            "mean": torch.zeros(1, 3, 1, 1),
            "std": torch.ones(1, 3, 1, 1),
        },
        cnn_dir / "model.pt",
    )
    loaded_cnn = load_final_model("custom_cnn", cnn_dir)
    cams = grad_cam(loaded_cnn.model, loaded_cnn.cam_layer(), torch.randn(2, 3, 150, 100))
    assert cams.shape == (2, 150, 100) and cams.min() >= 0 and cams.max() <= 1

    res = build_resnet18(pretrained=False, dropout=0.3)
    res_dir = tmp_path / "res_final"
    res_dir.mkdir()
    torch.save({"state_dict": res.state_dict(), "dropout": 0.3}, res_dir / "model.pt")
    loaded_res = load_final_model("transfer_resnet18", res_dir)
    assert isinstance(loaded_res.model.fc, torch.nn.Sequential)

    vgglite = build_cnn(dropout=0.3, batch_norm=True, adaptive_pool=(2, 2), double_conv=True)
    vgg_dir = tmp_path / "vgglite_final"
    vgg_dir.mkdir()
    torch.save(
        {
            "state_dict": vgglite.state_dict(),
            "dropout": 0.3,
            "batch_norm": True,
            "double_conv": True,
            "adaptive_pool": (2, 2),
            "mean": torch.zeros(1, 3, 1, 1),
            "std": torch.ones(1, 3, 1, 1),
        },
        vgg_dir / "model.pt",
    )
    loaded_vgg = load_final_model("custom_cnn", vgg_dir)
    vgg_cams = grad_cam(loaded_vgg.model, loaded_vgg.cam_layer(), torch.randn(2, 3, 150, 100))
    assert vgg_cams.shape == (2, 150, 100) and vgg_cams.min() >= 0 and vgg_cams.max() <= 1


def test_per_class_topk_table_and_plot(tmp_path) -> None:
    classes = ["a", "b", "c", "d"]
    y_true = np.array([0, 0, 1, 2, 3])
    probs = np.array(
        [
            [0.6, 0.2, 0.1, 0.1],  # a -> top1 hit
            [0.2, 0.5, 0.2, 0.1],  # a -> top1 miss, top3 hit (near-miss)
            [0.4, 0.3, 0.2, 0.1],  # b -> top1 miss, top3 hit (near-miss)
            [0.5, 0.2, 0.2, 0.1],  # c -> top1 miss, top3 hit (near-miss)
            [0.5, 0.3, 0.2, 0.0],  # d -> top1 miss, top3 miss
        ]
    )
    df = per_class_topk_table(y_true, probs, classes=classes, k=3)
    row_a = df.loc[df["genre"] == "a"].iloc[0]
    assert np.isclose(row_a["top_1_acc"], 0.5)
    assert np.isclose(row_a["top_3_acc"], 1.0)
    assert int(row_a["wrong_in_top_3"]) == 1
    assert np.isclose(row_a["near_miss_rate"], 1.0)

    row_d = df.loc[df["genre"] == "d"].iloc[0]
    assert np.isclose(row_d["top_3_acc"], 0.0)
    assert np.isclose(row_d["near_miss_rate"], 0.0)

    out_png = tmp_path / "topk.png"
    plot_topk_by_genre(df, out_png, k=3)
    assert out_png.exists() and out_png.stat().st_size > 0
