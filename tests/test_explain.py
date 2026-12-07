import numpy as np
import torch

from src.modeling.explain import grad_cam, nearest_neighbors, top_confused_pairs
from src.modeling.models import build_cnn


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
