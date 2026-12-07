"""Etapa 2: Consolidacao multi-label por work_key, desambiguacao e heranca hierarquica."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.checkpoint import iter_jsonl, save_json_atomic
from src.utils.config import DEFAULT_CONFIG_PATH, DEFAULT_TAXONOMY_PATH, load_pipeline_config
from src.utils.logging_utils import setup_logger


def normalize_subject(text: str) -> str:
    """Padroniza texto de subject para comparacao deterministica com regex."""
    cleaned = str(text or "").strip().lower()
    cleaned = re.sub(r"^[\s\-_.,;:\"'()\[\]]+|[\s\-_.,;:\"'()\[\]]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _compile_pattern_map(pattern_dict: dict[str, list[str]] | None) -> dict[str, list[re.Pattern[str]]]:
    """Compila dicionarios de regex por classe uma unica vez para desempenho."""
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for cls, patterns in (pattern_dict or {}).items():
        compiled[cls] = [re.compile(pat, flags=re.IGNORECASE) for pat in patterns]
    return compiled


def match_subjects_to_labels(
    subjects: list[str],
    taxonomy: dict[str, Any],
    compiled_pos: dict[str, list[re.Pattern[str]]] | None = None,
    compiled_neg: dict[str, list[re.Pattern[str]]] | None = None,
) -> tuple[set[str], set[str]]:
    """Identifica classes positivas e bloqueios negativos nos subjects brutos da obra."""
    pos_map = compiled_pos if compiled_pos is not None else _compile_pattern_map(taxonomy.get("subject_patterns"))
    neg_map = compiled_neg if compiled_neg is not None else _compile_pattern_map(taxonomy.get("negative_patterns"))

    matched_labels: set[str] = set()
    negative_hits: set[str] = set()

    normalized_subjects = [normalize_subject(s) for s in subjects if normalize_subject(s)]
    for subj in normalized_subjects:
        for cls in taxonomy["classes"]:
            neg_patterns = neg_map.get(cls, [])
            is_negative = any(pat.search(subj) for pat in neg_patterns)
            if is_negative:
                negative_hits.add(cls)
                continue

            pos_patterns = pos_map.get(cls, [])
            if any(pat.search(subj) for pat in pos_patterns):
                matched_labels.add(cls)

    return matched_labels, negative_hits


def classify_work_labels(
    source_queries: set[str] | list[str],
    subjects: list[str],
    taxonomy: dict[str, Any],
    compiled_pos: dict[str, list[re.Pattern[str]]] | None = None,
    compiled_neg: dict[str, list[re.Pattern[str]]] | None = None,
) -> dict[str, Any]:
    """Combina query de origem, subjects, desambiguacao negativa e heranca hierarquica."""
    classes: list[str] = list(taxonomy["classes"])
    hierarchy = taxonomy.get("hierarchy", {})
    non_fiction_children = list(hierarchy.get("non_fiction_children", []))
    fiction_classes = set(hierarchy.get("fiction_classes", []))

    source_set = {c for c in source_queries if c in classes}
    subject_matched, negative_hits = match_subjects_to_labels(
        subjects=subjects,
        taxonomy=taxonomy,
        compiled_pos=compiled_pos,
        compiled_neg=compiled_neg,
    )

    active: set[str] = set(source_set) | set(subject_matched)
    removed_by_disambiguation: set[str] = set()

    # Remove falso positivo trazido pela query quando ha termo negativo sem evidencia positiva valida.
    for cls in list(active):
        if cls in negative_hits and cls not in subject_matched:
            active.remove(cls)
            removed_by_disambiguation.add(cls)

    # Evita que livros de ficcao carreguem non_fiction por ruido de catalogacao.
    has_fiction = any(cls in fiction_classes for cls in active)
    if "non_fiction" in active and has_fiction and "non_fiction" not in subject_matched:
        active.remove("non_fiction")
        removed_by_disambiguation.add("non_fiction")

    # Aplica heranca hierarquica para subgeneros factuais quando nao ha classe ficcional ativa.
    inherited_labels: set[str] = set()
    has_non_fiction_child = any(child in active for child in non_fiction_children)
    has_fiction_after = any(cls in fiction_classes for cls in active)
    if has_non_fiction_child and not has_fiction_after and "non_fiction" not in active:
        active.add("non_fiction")
        inherited_labels.add("non_fiction")

    label_vector = {cls: (1 if cls in active else 0) for cls in classes}
    return {
        "labels": label_vector,
        "source_queries": sorted(source_set),
        "subject_matched_labels": sorted(subject_matched),
        "removed_by_disambiguation": sorted(removed_by_disambiguation),
        "inherited_labels": sorted(inherited_labels),
    }


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Remove duplicatas mantendo a ordem de aparicao."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def run_step2(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Agrupa registros por work_key e gera a tabela multi-label consolidada."""
    config, taxonomy, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step2_consolidate_labels", paths.logs / "step2_consolidate_labels.log")

    classes: list[str] = list(taxonomy["classes"])
    compiled_pos = _compile_pattern_map(taxonomy.get("subject_patterns"))
    compiled_neg = _compile_pattern_map(taxonomy.get("negative_patterns"))

    works_agg: dict[str, dict[str, Any]] = {}
    raw_records_read = 0

    for cls in classes:
        jsonl_path = paths.raw_metadata / f"{cls}.jsonl"
        if not jsonl_path.exists():
            logger.warning("Arquivo da classe '%s' nao encontrado: %s", cls, jsonl_path)
            continue

        for row in iter_jsonl(jsonl_path, logger=logger):
            raw_records_read += 1
            work_key = str(row.get("work_key") or "").strip()
            if not work_key:
                continue

            entry = works_agg.get(work_key)
            if entry is None:
                works_agg[work_key] = {
                    "work_key": work_key,
                    "title": str(row.get("title") or "").strip(),
                    "author_keys": list(row.get("author_key") or []),
                    "author_names": list(row.get("author_name") or []),
                    "first_publish_year": int(row["first_publish_year"]),
                    "cover_i": int(row["cover_i"]),
                    "subjects": list(row.get("subjects") or []),
                    "languages": list(row.get("language") or []),
                    "edition_count": int(row.get("edition_count") or 1),
                    "source_queries": {str(row.get("source_query_class") or cls)},
                }
            else:
                if not entry["title"] and row.get("title"):
                    entry["title"] = str(row["title"]).strip()
                entry["author_keys"].extend(row.get("author_key") or [])
                entry["author_names"].extend(row.get("author_name") or [])
                entry["subjects"].extend(row.get("subjects") or [])
                entry["languages"].extend(row.get("language") or [])
                entry["edition_count"] = max(entry["edition_count"], int(row.get("edition_count") or 1))
                entry["source_queries"].add(str(row.get("source_query_class") or cls))

    if not works_agg:
        raise RuntimeError("Nenhum registro valido encontrado em raw/metadata para consolidar.")

    consolidated_rows: list[dict[str, Any]] = []
    discarded_rows: list[dict[str, Any]] = []

    for work_key, entry in works_agg.items():
        author_keys = _dedupe_preserve_order(entry["author_keys"])
        author_names = _dedupe_preserve_order(entry["author_names"])
        subjects = _dedupe_preserve_order(entry["subjects"])
        languages = _dedupe_preserve_order(entry["languages"])

        label_info = classify_work_labels(
            source_queries=entry["source_queries"],
            subjects=subjects,
            taxonomy=taxonomy,
            compiled_pos=compiled_pos,
            compiled_neg=compiled_neg,
        )
        num_labels = sum(label_info["labels"].values())

        if num_labels == 0:
            discarded_rows.append(
                {
                    "work_key": work_key,
                    "title": entry["title"],
                    "cover_i": entry["cover_i"],
                    "source_queries": "|".join(label_info["source_queries"]),
                    "removed_by_disambiguation": "|".join(label_info["removed_by_disambiguation"]),
                    "reason": "zero_valid_labels_after_disambiguation",
                }
            )
            continue

        row_dict: dict[str, Any] = {
            "work_key": work_key,
            "cover_i": int(entry["cover_i"]),
            "title": entry["title"],
            "primary_author_key": author_keys[0] if author_keys else "",
            "primary_author_name": author_names[0] if author_names else "",
            "author_keys_json": json.dumps(author_keys, ensure_ascii=False),
            "first_publish_year": int(entry["first_publish_year"]),
            "edition_count": int(entry["edition_count"]),
            "languages": "|".join(languages),
            "subjects_json": json.dumps(subjects, ensure_ascii=False),
            "source_queries": "|".join(label_info["source_queries"]),
            "subject_matched_labels": "|".join(label_info["subject_matched_labels"]),
            "removed_by_disambiguation": "|".join(label_info["removed_by_disambiguation"]),
            "inherited_labels": "|".join(label_info["inherited_labels"]),
            "num_labels": num_labels,
        }
        row_dict.update(label_info["labels"])
        consolidated_rows.append(row_dict)

    consolidated_df = pd.DataFrame(consolidated_rows).sort_values("work_key").reset_index(drop=True)
    consolidated_path = paths.interim / "consolidated_works.parquet"
    consolidated_df.to_parquet(consolidated_path, index=False)
    # A fresh step 2 output makes the step 2b backup stale; remove it so 2b cannot read old data.
    (paths.interim / "consolidated_works_multilabel.parquet").unlink(missing_ok=True)

    discarded_df = pd.DataFrame(discarded_rows)
    discarded_path = paths.interim / "step2_discarded.csv"
    discarded_df.to_csv(discarded_path, index=False, encoding="utf-8")

    class_counts = {cls: int(consolidated_df[cls].sum()) for cls in classes} if not consolidated_df.empty else {}
    summary = {
        "step": "step2_consolidate_labels",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_records_read": raw_records_read,
        "unique_works_before_filter": len(works_agg),
        "unique_works_retained": len(consolidated_df),
        "discarded_zero_labels": len(discarded_rows),
        "unique_cover_ids": int(consolidated_df["cover_i"].nunique()) if not consolidated_df.empty else 0,
        "multilabel_works_count": int((consolidated_df["num_labels"] >= 2).sum()) if not consolidated_df.empty else 0,
        "class_counts": class_counts,
    }
    save_json_atomic(paths.interim / "consolidation_summary.json", summary)
    logger.info(
        "Etapa 2 concluida. Obras unicas retidas: %d (descartadas: %d, multi-label >=2: %d)",
        summary["unique_works_retained"],
        summary["discarded_zero_labels"],
        summary["multilabel_works_count"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Define argumentos CLI para consolidacao multi-label."""
    parser = argparse.ArgumentParser(description="Etapa 2: Consolidacao multi-label por work_key.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Caminho do dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Caminho do taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Diretorio raiz de dados (sobrescreve YAML/env)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step2(config_path=args.config, taxonomy_path=args.taxonomy, data_dir=args.data_dir)
