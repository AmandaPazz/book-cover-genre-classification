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


def test_rerun_after_new_step2_output_uses_new_data(tmp_path) -> None:
    from src.pipeline.step2b_select_single_label import run_step2b

    current = tmp_path / "interim" / "consolidated_works.parquet"
    backup = tmp_path / "interim" / "consolidated_works_multilabel.parquet"
    current.parent.mkdir(parents=True)

    def step2_output(keys: range) -> pd.DataFrame:
        rows = [{**_row(i, fantasy=1), "cover_i": i} for i in keys]
        full = {"science_fiction": 0, "thriller_mystery": 0, "romance": 0, "memoir_biography": 0,
                "comics_graphic_novels": 0, "self_help_psychology": 0}
        return pd.DataFrame([{**r, **full} for r in rows])

    step2_output(range(3)).to_parquet(current, index=False)
    run_step2b(data_dir=tmp_path)
    assert len(pd.read_parquet(current)) == 3

    # Rerun without a new step 2: the backup is the input, so the result does not change.
    run_step2b(data_dir=tmp_path)
    assert len(pd.read_parquet(current)) == 3 and len(pd.read_parquet(backup)) == 3

    # New step 2 output (no `label` column): it must replace the backup.
    step2_output(range(10, 15)).to_parquet(current, index=False)
    run_step2b(data_dir=tmp_path)
    assert pd.read_parquet(current)["work_key"].tolist() == [f"/works/OL{i}W" for i in range(10, 15)]
    assert len(pd.read_parquet(backup)) == 5


def test_step2_removes_stale_step2b_backup(tmp_path) -> None:
    import json

    from src.pipeline.step2_consolidate_labels import run_step2

    raw = tmp_path / "raw" / "metadata" / "fantasy.jsonl"
    raw.parent.mkdir(parents=True)
    record = {"work_key": "/works/OL1W", "title": "A", "first_publish_year": 2010, "cover_i": 1,
              "subjects": ["Fantasy fiction"], "source_query_class": "fantasy"}
    raw.write_text(json.dumps(record) + "\n", encoding="utf-8")
    backup = tmp_path / "interim" / "consolidated_works_multilabel.parquet"
    backup.parent.mkdir(parents=True)
    backup.write_bytes(b"stale")

    run_step2(data_dir=tmp_path)

    assert (tmp_path / "interim" / "consolidated_works.parquet").exists()
    assert not backup.exists()
