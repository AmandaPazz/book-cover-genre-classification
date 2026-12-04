"""Testes unitarios para deduplicacao MD5/pHash e uniao logica (OR) de rotulos."""

from src.pipeline.step4_validate_clean import (
    cluster_exact_and_visual_duplicates,
    merge_duplicate_cluster,
)

CLASSES = [
    "fantasy",
    "horror",
    "science_fiction",
    "thriller_mystery",
    "romance",
    "non_fiction",
    "memoir_biography",
    "history",
    "comics_graphic_novels",
    "self_help_psychology",
]


def _make_record(work_key: str, width: int, height: int, md5: str, phash_int: int, active: list[str]) -> dict:
    rec = {
        "work_key": work_key,
        "cover_i": 100,
        "width": width,
        "height": height,
        "md5": md5,
        "phash_int": phash_int,
        "phash_hex": f"{phash_int:016x}",
    }
    for cls in CLASSES:
        rec[cls] = 1 if cls in active else 0
    return rec


def test_merge_duplicate_cluster_preserves_highest_resolution_and_or_labels() -> None:
    rec_small = _make_record("/works/OL1W", 200, 300, "abc", 0x0000000000000000, ["fantasy"])
    rec_large = _make_record("/works/OL2W", 400, 600, "def", 0x0000000000000003, ["romance"])

    clusters = cluster_exact_and_visual_duplicates([rec_small, rec_large], phash_threshold=6)
    assert len(clusters) == 1

    canonical, dropped = merge_duplicate_cluster(clusters[0], classes=CLASSES)
    assert canonical["work_key"] == "/works/OL2W"
    assert canonical["fantasy"] == 1
    assert canonical["romance"] == 1
    assert canonical["num_labels"] == 2
    assert len(dropped) == 1
    assert dropped[0]["discard_reason"] == "duplicate_visual_phash"


def test_exact_md5_duplicate_is_marked_properly_even_with_distant_phash() -> None:
    rec_a = _make_record("/works/OL10W", 300, 450, "same_md5", 0x0000000000000000, ["horror"])
    rec_b = _make_record("/works/OL20W", 300, 450, "same_md5", 0xFFFFFFFFFFFFFFFF, ["thriller_mystery"])

    clusters = cluster_exact_and_visual_duplicates([rec_a, rec_b], phash_threshold=4)
    assert len(clusters) == 1

    canonical, dropped = merge_duplicate_cluster(clusters[0], classes=CLASSES)
    assert canonical["work_key"] == "/works/OL10W"
    assert canonical["horror"] == 1
    assert canonical["thriller_mystery"] == 1
    assert dropped[0]["discard_reason"] == "duplicate_exact_md5"
