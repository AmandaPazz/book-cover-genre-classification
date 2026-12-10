"""Modular backend helpers for the Book Cover Genre Studio web application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.modeling.data import CLASSES

GENRE_LABELS_PT: dict[str, str] = {
    "fantasy": "Fantasia",
    "horror": "Terror",
    "science_fiction": "Ficção Científica",
    "thriller_mystery": "Suspense e Mistério",
    "romance": "Romance",
    "memoir_biography": "Memórias e Biografia",
    "history": "História",
    "comics_graphic_novels": "Quadrinhos e Graphic Novels",
    "self_help_psychology": "Autoajuda e Psicologia",
}

GENRE_LABELS_EN: dict[str, str] = {
    "fantasy": "Fantasy",
    "horror": "Horror",
    "science_fiction": "Science Fiction",
    "thriller_mystery": "Thriller & Mystery",
    "romance": "Romance",
    "memoir_biography": "Memoir & Biography",
    "history": "History",
    "comics_graphic_novels": "Comics & Graphic Novels",
    "self_help_psychology": "Self-Help & Psychology",
}


def format_genre_label(genre: str, lang: str = "pt") -> str:
    """Return a readable genre name for the selected UI language."""
    mapping = GENRE_LABELS_PT if lang.lower().startswith("pt") else GENRE_LABELS_EN
    return mapping.get(genre, genre.replace("_", " ").title())


@dataclass(frozen=True)
class ProjectDirs:
    repo_root: Path
    outputs_dir: Path | None
    data_dir: Path | None


def _is_valid_outputs_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    markers = (
        path / "final" / "test_metrics.json",
        path / "final" / "model.pt",
        path / "transfer_resnet18" / "model.pt",
        path / "custom_cnn" / "model.pt",
        path / "features_linear" / "model.joblib",
    )
    return any(marker.exists() for marker in markers)


def _is_valid_data_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "images" / "clean").is_dir() or (path / "processed" / "dataset_manifest.csv").is_file()


def resolve_project_dirs(repo_root: str | Path) -> ProjectDirs:
    """Locate outputs/ and data/ directories under standard or Drive-extracted folders."""
    root = Path(repo_root)
    candidate_bases = [root, root / "tasi-book-covers"]
    for extra in sorted(root.glob("tasi-book-covers-*")):
        if extra.is_dir():
            candidate_bases.append(extra)
            candidate_bases.append(extra / "tasi-book-covers")

    outputs_dir = next((base / "outputs" for base in candidate_bases if _is_valid_outputs_dir(base / "outputs")), None)
    data_dir = next((base / "data" for base in candidate_bases if _is_valid_data_dir(base / "data")), None)

    return ProjectDirs(repo_root=root, outputs_dir=outputs_dir, data_dir=data_dir)


__all__ = [
    "CLASSES",
    "GENRE_LABELS_EN",
    "GENRE_LABELS_PT",
    "ProjectDirs",
    "format_genre_label",
    "resolve_project_dirs",
]
