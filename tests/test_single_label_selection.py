import pandas as pd

from src.pipeline.step2b_select_single_label import (
    cap_per_genre,
    label_count_histogram,
    select_single_label,
    single_label_genres,
    top_genre_pairs,
)

GENRES = single_label_genres(["fantasy", "horror", "non_fiction", "history"])


def _row(i: int, fantasy: int = 0, horror: int = 0, non_fiction: int = 0, history: int = 0) -> dict:
    return {
        "work_key": f"/works/OL{i}W",
        "fantasy": fantasy,
        "horror": horror,
        "non_fiction": non_fiction,
        "history": history,
        "num_labels": fantasy + horror + non_fiction + history,
    }


def test_genres_exclude_non_fiction() -> None:
    assert GENRES == ["fantasy", "horror", "history"]


def test_exactly_one_filter_ignores_non_fiction() -> None:
    df = pd.DataFrame(
        [
            _row(1, fantasy=1),
            _row(2, fantasy=1, horror=1),
            _row(3, history=1, non_fiction=1),
            _row(4, non_fiction=1),
        ]
    )
    out = select_single_label(df, GENRES)
    assert out["work_key"].tolist() == ["/works/OL1W", "/works/OL3W"]
    assert out["label"].tolist() == ["fantasy", "history"]
    assert out["non_fiction"].sum() == 0
    assert out["num_labels"].tolist() == [1, 1]


def test_cap_per_genre_is_seeded_and_keeps_small_genres() -> None:
    df = pd.DataFrame([_row(i, fantasy=1) for i in range(10)] + [_row(100 + i, horror=1) for i in range(2)])
    single = select_single_label(df, GENRES)

    a = cap_per_genre(single, max_per_genre=3, seed=42)
    b = cap_per_genre(single.sample(frac=1, random_state=0), max_per_genre=3, seed=42)

    assert a["label"].value_counts().to_dict() == {"fantasy": 3, "horror": 2}
    assert a["work_key"].tolist() == b["work_key"].tolist()


def test_summary_helpers() -> None:
    df = pd.DataFrame(
        [_row(1, fantasy=1), _row(2, fantasy=1, horror=1), _row(3, fantasy=1, horror=1), _row(4, non_fiction=1)]
    )
    assert label_count_histogram(df, GENRES) == {"0": 1, "1": 1, "2": 2}
    assert top_genre_pairs(df, GENRES) == [{"pair": ["fantasy", "horror"], "count": 2}]
