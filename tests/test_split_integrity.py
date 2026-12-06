"""Testes unitarios para split estratificado multi-label agrupado por autor e zero leakage."""

import numpy as np
import pandas as pd

from src.pipeline.step5_split_and_report import (
    assign_author_groups,
    group_iterative_multilabel_split,
    verify_split_integrity,
)

CLASSES = ["fantasy", "romance", "history", "non_fiction"]


def test_group_split_prevents_author_leakage_and_preserves_proportions() -> None:
    rng = np.random.default_rng(123)
    rows = []
    # Cria 60 obras distribuidas entre 20 autores (3 livros por autor) e rotulos multi-label.
    for i in range(60):
        author_idx = i // 3
        fantasy = int(i % 2 == 0)
        romance = int(i % 3 == 0)
        history = int(i % 5 == 0)
        non_fiction = int(history == 1 and fantasy == 0)
        if fantasy + romance + history + non_fiction == 0:
            fantasy = 1
        rows.append(
            {
                "work_key": f"/works/OL{i}W",
                "primary_author_key": f"/authors/OL{author_idx}A",
                "primary_author_name": f"Author {author_idx}",
                "md5": f"md5_{i}",
                "phash_hex": f"{i:016x}",
                "fantasy": fantasy,
                "romance": romance,
                "history": history,
                "non_fiction": non_fiction,
            }
        )

    df = pd.DataFrame(rows)
    df["split_group_id"] = assign_author_groups(df, group_by_author=True, generic_authors=["various"])
    labels_matrix = df[CLASSES].to_numpy(dtype=np.int64)

    df["split"] = group_iterative_multilabel_split(
        groups=df["split_group_id"].to_numpy(),
        labels_matrix=labels_matrix,
        ratios=(0.70, 0.15, 0.15),
        seed=42,
    )

    integrity = verify_split_integrity(df, classes=CLASSES, group_by_author=True)
    assert integrity["zero_leakage_verified"] is True
    assert integrity["group_overlap"] == 0
    assert set(df["split"].unique()) == {"train", "val", "test"}

    # Verifica que o split de treino ficou proximo de 70% e todos os splits tem amostras.
    train_frac = (df["split"] == "train").mean()
    assert 0.55 <= train_frac <= 0.85
    assert (df["split"] == "val").sum() >= 3
    assert (df["split"] == "test").sum() >= 3


def test_generic_authors_fall_back_to_work_key_groups() -> None:
    df = pd.DataFrame(
        [
            {"work_key": "/works/OL1W", "primary_author_key": "/authors/OL9A", "primary_author_name": "Various"},
            {"work_key": "/works/OL2W", "primary_author_key": "", "primary_author_name": ""},
            {"work_key": "/works/OL3W", "primary_author_key": "/authors/OL5A", "primary_author_name": "Jane Doe"},
        ]
    )
    groups = assign_author_groups(df, group_by_author=True, generic_authors=["various", ""])
    assert groups.tolist() == ["work:/works/OL1W", "work:/works/OL2W", "author:/authors/OL5A"]


def test_single_label_drop_and_balance() -> None:
    from src.pipeline.step5_split_and_report import drop_and_balance_single_label

    classes = ["fantasy", "romance", "history"]
    rows = []
    for i, (f, r, h) in enumerate([(1, 0, 0)] * 5 + [(0, 1, 0)] * 3 + [(0, 0, 1)] * 4 + [(1, 1, 0)] * 2):
        rows.append({"work_key": f"/works/OL{i}W", "fantasy": f, "romance": r, "history": h})
    df = pd.DataFrame(rows)

    out, info = drop_and_balance_single_label(df, classes=classes, seed=42)
    again, _ = drop_and_balance_single_label(df.iloc[::-1], classes=classes, seed=42)

    assert info["dropped_not_single_label"] == 2
    assert info["counts_before_balancing"] == {"fantasy": 5, "romance": 3, "history": 4}
    assert info["counts_after_balancing"] == {"fantasy": 3, "romance": 3, "history": 3}
    assert (out[classes].sum(axis=1) == 1).all()
    assert out["work_key"].tolist() == again["work_key"].tolist()
