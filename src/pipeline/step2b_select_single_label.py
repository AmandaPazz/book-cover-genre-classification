"""Step 2b: keep only books with exactly one genre, capped per genre, before cover download."""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.utils.checkpoint import save_json_atomic
from src.utils.config import DEFAULT_CONFIG_PATH, DEFAULT_TAXONOMY_PATH, load_pipeline_config
from src.utils.logging_utils import setup_logger

EXCLUDED_CLASS = "non_fiction"


def is_fresh_step2_output(columns) -> bool:
    return "label" not in columns


def single_label_genres(taxonomy_classes: list[str]) -> list[str]:
    return [c for c in taxonomy_classes if c != EXCLUDED_CLASS]


def label_count_histogram(df: pd.DataFrame, genres: list[str]) -> dict[str, int]:
    counts = df[genres].sum(axis=1).value_counts().sort_index()
    return {str(int(k)): int(v) for k, v in counts.items()}


def top_genre_pairs(df: pd.DataFrame, genres: list[str], n: int = 15) -> list[dict[str, Any]]:
    two_label = df[df[genres].sum(axis=1) == 2]
    pairs = Counter(
        tuple(g for g in genres if row[g] == 1)
        for _, row in two_label[genres].iterrows()
    )
    return [{"pair": list(pair), "count": count} for pair, count in pairs.most_common(n)]


def select_single_label(df: pd.DataFrame, genres: list[str]) -> pd.DataFrame:
    """Rows with exactly one genre (non_fiction ignored), with non_fiction zeroed and a `label` column."""
    out = df[df[genres].sum(axis=1) == 1].copy()
    if EXCLUDED_CLASS in out.columns:
        out[EXCLUDED_CLASS] = 0
    if "num_labels" in out.columns:
        out["num_labels"] = 1
    out["label"] = out[genres].idxmax(axis=1)
    return out


def cap_per_genre(df: pd.DataFrame, max_per_genre: int, seed: int) -> pd.DataFrame:
    """Seeded sample of at most max_per_genre rows per label; smaller genres keep everything."""
    # Sorting first makes the seeded shuffle independent of the input row order.
    shuffled = df.sort_values("work_key").sample(frac=1, random_state=seed)
    sampled = shuffled.groupby("label").head(max_per_genre)
    return sampled.sort_values("work_key").reset_index(drop=True)


def run_step2b(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
    max_per_genre: int = 1100,
) -> dict[str, Any]:
    config, taxonomy, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step2b_select_single_label", paths.logs / "step2b_select_single_label.log")

    current_path = paths.interim / "consolidated_works.parquet"
    backup_path = paths.interim / "consolidated_works_multilabel.parquet"
    if not current_path.exists():
        raise FileNotFoundError(f"Step 2 output not found: {current_path}")
    # No `label` column means step 2 wrote this file after our last run: back it up as the new input.
    # Otherwise it is our own output and the backup holds the multi-label input.
    if is_fresh_step2_output(pq.read_schema(current_path).names):
        shutil.copy2(current_path, backup_path)
    elif not backup_path.exists():
        raise FileNotFoundError(f"{current_path} was already selected but {backup_path} is missing; rerun step 2.")

    genres = single_label_genres(list(taxonomy["classes"]))
    seed = int(config["project"].get("seed", 42))

    df = pd.read_parquet(backup_path)
    single = select_single_label(df, genres)
    capped = cap_per_genre(single, max_per_genre=max_per_genre, seed=seed)
    capped.to_parquet(current_path, index=False)

    summary = {
        "step": "step2b_select_single_label",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "genres": genres,
        "max_per_genre": max_per_genre,
        "seed": seed,
        "input_rows": len(df),
        "rows_per_label_count": label_count_histogram(df, genres),
        "single_label_per_genre_before_cap": {g: int((single["label"] == g).sum()) for g in genres},
        "single_label_per_genre_after_cap": {g: int((capped["label"] == g).sum()) for g in genres},
        "output_rows": len(capped),
        "top_genre_pairs_in_2_label_rows": top_genre_pairs(df, genres, n=15),
    }
    save_json_atomic(paths.interim / "selection_summary.json", summary)
    logger.info("Step 2b done. Input=%d | single-label=%d | after cap=%d", len(df), len(single), len(capped))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2b: single-label selection.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Path to taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Data root directory (overrides YAML/env)")
    parser.add_argument("--max-per-genre", type=int, default=1100, help="Maximum books kept per genre")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step2b(
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        data_dir=args.data_dir,
        max_per_genre=args.max_per_genre,
    )
