"""Etapa 1: Coleta de metadados de livros na Open Library Search API com checkpoint."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.checkpoint import append_jsonl, iter_jsonl, load_json, save_json_atomic
from src.utils.config import DEFAULT_CONFIG_PATH, DEFAULT_TAXONOMY_PATH, DataPaths, load_pipeline_config
from src.utils.http_client import OpenLibraryClient
from src.utils.logging_utils import setup_logger


def build_search_query(
    class_query: str,
    year_start: int,
    year_end: int,
    language: str | None = "eng",
    require_cover: bool = True,
) -> str:
    """Monta a query Solr combinando genero, faixa de anos, idioma e presenca de capa."""
    parts = [
        f"({class_query})",
        f"first_publish_year:[{int(year_start)} TO {int(year_end)}]",
    ]
    if language:
        parts.append(f"language:{language}")
    if require_cover:
        parts.append("cover_i:[1 TO *]")
    return " AND ".join(parts)


def _split_quota_across_windows(total_target: int, windows: list[list[int]]) -> list[int]:
    """Distribui a meta bruta igualmente entre as janelas temporais configuradas."""
    if not windows:
        return []
    base = total_target // len(windows)
    remainder = total_target % len(windows)
    return [base + (1 if idx < remainder else 0) for idx in range(len(windows))]


def normalize_search_doc(
    doc: dict[str, Any],
    query_class: str,
    year_window: tuple[int, int],
    year_min: int,
    year_max: int,
) -> dict[str, Any] | None:
    """Valida e normaliza um documento bruto retornado pela Open Library Search API."""
    work_key = str(doc.get("key") or "").strip()
    if not work_key.startswith("/works/"):
        return None

    raw_cover = doc.get("cover_i")
    try:
        cover_id = int(raw_cover)
    except (TypeError, ValueError):
        return None
    if cover_id <= 0:
        return None

    raw_year = doc.get("first_publish_year")
    try:
        publish_year = int(raw_year)
    except (TypeError, ValueError):
        return None
    if publish_year < year_min or publish_year > year_max:
        return None

    title = str(doc.get("title") or "").strip()
    author_keys = [str(k).strip() for k in (doc.get("author_key") or []) if str(k).strip()]
    author_names = [str(n).strip() for n in (doc.get("author_name") or []) if str(n).strip()]
    subjects = [str(s).strip() for s in (doc.get("subject") or []) if str(s).strip()]
    languages = [str(lang).strip() for lang in (doc.get("language") or []) if str(lang).strip()]

    try:
        edition_count = int(doc.get("edition_count") or 1)
    except (TypeError, ValueError):
        edition_count = 1

    return {
        "work_key": work_key,
        "title": title,
        "author_key": author_keys,
        "author_name": author_names,
        "first_publish_year": publish_year,
        "cover_i": cover_id,
        "subjects": subjects,
        "language": languages,
        "edition_count": edition_count,
        "source_query_class": query_class,
        "collected_window": f"{year_window[0]}-{year_window[1]}",
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_existing_work_keys(jsonl_path: Path, logger: Any) -> set[str]:
    """Recupera work_keys ja salvos para evitar duplicacao dentro da mesma classe."""
    seen: set[str] = set()
    for row in iter_jsonl(jsonl_path, logger=logger):
        work_key = row.get("work_key")
        if work_key:
            seen.add(str(work_key))
    return seen


def collect_class_metadata(
    class_name: str,
    class_query: str,
    config: dict[str, Any],
    paths: DataPaths,
    client: OpenLibraryClient,
    logger: Any,
    target_override: int | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Coleta metadados de uma classe alvo com fatiamento temporal e retomada por checkpoint."""
    collection_cfg = config["collection"]
    search_url = collection_cfg["search_api_url"]
    year_min = int(collection_cfg["year_min"])
    year_max = int(collection_cfg["year_max"])
    windows = collection_cfg.get("year_windows") or [[year_min, year_max]]
    language = collection_cfg.get("language")
    require_cover = bool(collection_cfg.get("require_cover_in_query", True))
    target_total = int(target_override or collection_cfg["target_raw_per_class"])
    page_size = int(collection_cfg.get("page_size", 100))
    max_pages_per_window = int(collection_cfg.get("max_pages_per_window", 15))
    fields_param = ",".join(collection_cfg["fields"])

    jsonl_path = paths.raw_metadata / f"{class_name}.jsonl"
    checkpoint_path = paths.raw_metadata / f"{class_name}.checkpoint.json"

    if reset:
        if jsonl_path.exists():
            jsonl_path.unlink()
        if checkpoint_path.exists():
            checkpoint_path.unlink()

    checkpoint = load_json(checkpoint_path, default={})
    windows_state: dict[str, Any] = checkpoint.get("windows", {})
    seen_work_keys = _load_existing_work_keys(jsonl_path, logger=logger)
    quotas = _split_quota_across_windows(target_total, windows)

    logger.info(
        "Classe '%s': meta=%d | registros ja coletados=%d",
        class_name,
        target_total,
        len(seen_work_keys),
    )

    for window, window_quota in zip(windows, quotas):
        y_start, y_end = int(window[0]), int(window[1])
        window_key = f"{y_start}-{y_end}"
        w_state = windows_state.get(window_key, {"next_page": 1, "collected": 0, "done": False})

        if w_state.get("done"):
            logger.info("  Janela %s ja concluida (%d registros).", window_key, w_state.get("collected", 0))
            continue

        query_str = build_search_query(
            class_query=class_query,
            year_start=y_start,
            year_end=y_end,
            language=language,
            require_cover=require_cover,
        )
        page = int(w_state.get("next_page", 1))
        collected_in_window = int(w_state.get("collected", 0))

        while collected_in_window < window_quota and page <= max_pages_per_window:
            params = {
                "q": query_str,
                "fields": fields_param,
                "limit": page_size,
                "page": page,
            }
            payload = client.get_json(search_url, params=params)
            docs = payload.get("docs") or []
            num_found = int(payload.get("numFound") or 0)

            if not docs:
                w_state["done"] = True
                break

            batch: list[dict[str, Any]] = []
            for doc in docs:
                normalized = normalize_search_doc(
                    doc=doc,
                    query_class=class_name,
                    year_window=(y_start, y_end),
                    year_min=year_min,
                    year_max=year_max,
                )
                if normalized is None:
                    continue
                work_key = normalized["work_key"]
                if work_key in seen_work_keys:
                    continue
                seen_work_keys.add(work_key)
                batch.append(normalized)
                collected_in_window += 1
                if collected_in_window >= window_quota:
                    break

            if batch:
                append_jsonl(jsonl_path, batch)

            logger.info(
                "  [%s | %s] pagina %d -> +%d validos (janela: %d/%d | numFound=%d)",
                class_name,
                window_key,
                page,
                len(batch),
                collected_in_window,
                window_quota,
                num_found,
            )

            page += 1
            reached_end = (page - 1) * page_size >= num_found
            done_window = collected_in_window >= window_quota or page > max_pages_per_window or reached_end
            w_state = {
                "next_page": page,
                "collected": collected_in_window,
                "done": bool(done_window),
                "num_found": num_found,
            }
            windows_state[window_key] = w_state
            save_json_atomic(
                checkpoint_path,
                {
                    "class_name": class_name,
                    "target_total": target_total,
                    "total_unique_in_class": len(seen_work_keys),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "windows": windows_state,
                },
            )
            if done_window:
                break

    return {
        "class_name": class_name,
        "collected_unique_works": len(seen_work_keys),
        "target_raw": target_total,
        "jsonl_path": jsonl_path.as_posix(),
        "windows": windows_state,
    }


def run_step1(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
    classes_filter: list[str] | None = None,
    target_override: int | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Executa a Etapa 1 para todas as classes selecionadas e salva resumo consolidado."""
    config, taxonomy, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step1_collect_metadata", paths.logs / "step1_collect_metadata.log")

    all_classes: list[str] = list(taxonomy["classes"])
    search_queries: dict[str, str] = dict(taxonomy["search_queries"])
    selected_classes = classes_filter if classes_filter else all_classes

    invalid = [c for c in selected_classes if c not in search_queries]
    if invalid:
        raise ValueError(f"Classes desconhecidas sem query configurada: {invalid}")

    collection_cfg = config["collection"]
    client = OpenLibraryClient(
        user_agent=config["project"]["user_agent"],
        rate_limit_rps=float(collection_cfg.get("search_rate_limit_rps", 1.0)),
        timeout_seconds=float(collection_cfg.get("search_timeout_seconds", 30.0)),
        max_retries=int(collection_cfg.get("search_max_retries", 5)),
        logger=logger,
    )

    per_class_summary: dict[str, Any] = {}
    for class_name in selected_classes:
        per_class_summary[class_name] = collect_class_metadata(
            class_name=class_name,
            class_query=search_queries[class_name],
            config=config,
            paths=paths,
            client=client,
            logger=logger,
            target_override=target_override,
            reset=reset,
        )

    summary = {
        "step": "step1_collect_metadata",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "language_filter": collection_cfg.get("language"),
        "year_range": [collection_cfg.get("year_min"), collection_cfg.get("year_max")],
        "total_raw_records_across_classes": sum(
            item["collected_unique_works"] for item in per_class_summary.values()
        ),
        "classes": per_class_summary,
    }
    save_json_atomic(paths.raw_metadata / "collection_summary.json", summary)
    logger.info(
        "Etapa 1 concluida. Total bruto somado entre classes: %d",
        summary["total_raw_records_across_classes"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Define argumentos de linha de comando para execucao local ou via notebook."""
    parser = argparse.ArgumentParser(description="Etapa 1: Coleta de metadados na Open Library.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Caminho do dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Caminho do taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Diretorio raiz de dados (sobrescreve YAML/env)")
    parser.add_argument("--classes", nargs="*", default=None, help="Lista opcional de classes especificas")
    parser.add_argument("--target-per-class", type=int, default=None, help="Meta bruta por classe")
    parser.add_argument("--reset", action="store_true", help="Apaga coleta anterior das classes selecionadas")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step1(
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        data_dir=args.data_dir,
        classes_filter=args.classes,
        target_override=args.target_per_class,
        reset=args.reset,
    )
