"""Testes unitarios para mapeamento de subjects, desambiguacao e heranca hierarquica."""

from pathlib import Path

from src.pipeline.step2_consolidate_labels import classify_work_labels
from src.utils.config import load_yaml

TAXONOMY_PATH = Path("configs/taxonomy_rules.yaml")


def test_historical_fiction_does_not_activate_history_or_non_fiction() -> None:
    taxonomy = load_yaml(TAXONOMY_PATH)
    result = classify_work_labels(
        source_queries={"history", "romance"},
        subjects=["Historical fiction", "Love stories", "England -- Fiction"],
        taxonomy=taxonomy,
    )
    labels = result["labels"]
    assert labels["romance"] == 1
    assert labels["history"] == 0
    assert labels["non_fiction"] == 0
    assert "history" in result["removed_by_disambiguation"]


def test_psychological_thriller_does_not_activate_self_help_or_non_fiction() -> None:
    taxonomy = load_yaml(TAXONOMY_PATH)
    result = classify_work_labels(
        source_queries={"self_help_psychology", "thriller_mystery"},
        subjects=["Psychological thriller", "Suspense fiction", "Mystery"],
        taxonomy=taxonomy,
    )
    labels = result["labels"]
    assert labels["thriller_mystery"] == 1
    assert labels["self_help_psychology"] == 0
    assert labels["non_fiction"] == 0
    assert "self_help_psychology" in result["removed_by_disambiguation"]


def test_factual_subgenres_inherit_non_fiction() -> None:
    taxonomy = load_yaml(TAXONOMY_PATH)
    result = classify_work_labels(
        source_queries={"memoir_biography"},
        subjects=["Biography", "Autobiography", "History", "World War II"],
        taxonomy=taxonomy,
    )
    labels = result["labels"]
    assert labels["memoir_biography"] == 1
    assert labels["history"] == 1
    assert labels["non_fiction"] == 1
    assert "non_fiction" in result["inherited_labels"]


def test_non_fiction_graphic_novel_keeps_both_and_inherits() -> None:
    taxonomy = load_yaml(TAXONOMY_PATH)
    result = classify_work_labels(
        source_queries={"comics_graphic_novels"},
        subjects=["Graphic novels", "Memoirs", "Biography"],
        taxonomy=taxonomy,
    )
    labels = result["labels"]
    assert labels["comics_graphic_novels"] == 1
    assert labels["memoir_biography"] == 1
    assert labels["non_fiction"] == 1


def test_non_fiction_pattern_is_not_blocked_by_fiction_word() -> None:
    taxonomy = load_yaml(TAXONOMY_PATH)
    result = classify_work_labels(
        source_queries=set(),
        subjects=["Non-fiction", "Nonfiction"],
        taxonomy=taxonomy,
    )
    assert result["labels"]["non_fiction"] == 1
