"""Etapa 3: Download resiliente das capas unicas com retomada e sharding."""

from __future__ import annotations

import argparse
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.utils.checkpoint import append_jsonl, iter_jsonl, save_json_atomic
from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_TAXONOMY_PATH,
    DataPaths,
    image_shard_path,
    load_pipeline_config,
)
from src.utils.http_client import OpenLibraryClient
from src.utils.logging_utils import setup_logger


def _load_completed_covers(log_path: Path, paths: DataPaths, buckets: int, logger: Any) -> dict[int, str]:
    """Mapeia cover_ids ja resolvidos (baixados com arquivo valido ou 404 definitivo)."""
    resolved: dict[int, str] = {}
    for entry in iter_jsonl(log_path, logger=logger):
        cover_id = entry.get("cover_i")
        status = entry.get("status")
        if cover_id is None or not status:
            continue
        cid = int(cover_id)
        if status == "ok":
            img_path = image_shard_path(paths.images_raw, cid, buckets=buckets)
            if img_path.exists() and img_path.stat().st_size > 0:
                resolved[cid] = "ok"
        elif status == "not_found_404":
            resolved[cid] = "not_found_404"
    return resolved


def _download_single_cover(
    cover_id: int,
    url_template: str,
    images_raw_dir: Path,
    buckets: int,
    client: OpenLibraryClient,
) -> dict[str, Any]:
    """Baixa uma capa individual, grava atomicamente em disco e retorna evento de log."""
    target_path = image_shard_path(images_raw_dir, cover_id, buckets=buckets)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Caso o arquivo ja exista em disco de uma execucao sem log, evita baixar novamente.
    if target_path.exists() and target_path.stat().st_size > 0:
        return {
            "cover_i": cover_id,
            "status": "ok",
            "http_status": 200,
            "bytes": target_path.stat().st_size,
            "relpath": target_path.relative_to(images_raw_dir).as_posix(),
            "error": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    url = url_template.format(cover_id=cover_id)
    result = client.download_image(url)

    if result.ok and result.content is not None:
        tmp_path = target_path.with_name(f"{target_path.name}.tmp")
        with tmp_path.open("wb") as handle:
            handle.write(result.content)
        os.replace(tmp_path, target_path)
        return {
            "cover_i": cover_id,
            "status": "ok",
            "http_status": result.status_code,
            "bytes": len(result.content),
            "relpath": target_path.relative_to(images_raw_dir).as_posix(),
            "error": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    status = "not_found_404" if result.status_code == 404 else "error"
    return {
        "cover_i": cover_id,
        "status": status,
        "http_status": result.status_code,
        "bytes": 0,
        "relpath": None,
        "error": result.error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_step3(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
    max_workers_override: int | None = None,
    rps_override: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Executa o download concorrente e retomavel de todas as capas unicas da Etapa 2."""
    config, _, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step3_download_covers", paths.logs / "step3_download_covers.log")

    consolidated_path = paths.interim / "consolidated_works.parquet"
    if not consolidated_path.exists():
        raise FileNotFoundError(f"Arquivo da Etapa 2 nao encontrado: {consolidated_path}")

    df = pd.read_parquet(consolidated_path, columns=["cover_i"])
    unique_covers = sorted({int(cid) for cid in df["cover_i"].dropna().tolist()})

    download_cfg = config["download"]
    buckets = int(download_cfg.get("shard_buckets", 100))
    max_workers = int(max_workers_override or download_cfg.get("max_workers", 3))
    rate_limit_rps = float(rps_override or download_cfg.get("rate_limit_rps", 1.5))
    timeout_seconds = float(download_cfg.get("timeout_seconds", 30.0))
    max_retries = int(download_cfg.get("max_retries", 5))
    url_template = config["collection"]["covers_api_template"]

    log_path = paths.interim / "download_log.jsonl"
    resolved = _load_completed_covers(log_path, paths=paths, buckets=buckets, logger=logger)
    pending = [cid for cid in unique_covers if cid not in resolved]
    if limit is not None and limit > 0:
        pending = pending[: int(limit)]

    logger.info(
        "Capas unicas=%d | ja resolvidas=%d | pendentes=%d | workers=%d | rps=%.2f",
        len(unique_covers),
        len(resolved),
        len(pending),
        max_workers,
        rate_limit_rps,
    )

    client = OpenLibraryClient(
        user_agent=config["project"]["user_agent"],
        rate_limit_rps=rate_limit_rps,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        logger=logger,
    )

    log_lock = threading.Lock()
    session_counts = {"ok": 0, "not_found_404": 0, "error": 0}

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _download_single_cover,
                    cid,
                    url_template,
                    paths.images_raw,
                    buckets,
                    client,
                ): cid
                for cid in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Baixando capas"):
                event = future.result()
                session_counts[event["status"]] = session_counts.get(event["status"], 0) + 1
                with log_lock:
                    append_jsonl(log_path, [event])

    # Consolida estado final lendo o log atualizado para refletir execucoes retomadas.
    final_status: dict[int, str] = {}
    for entry in iter_jsonl(log_path, logger=logger):
        cid = entry.get("cover_i")
        status = entry.get("status")
        if cid is not None and status:
            final_status[int(cid)] = str(status)

    ok_total = sum(1 for cid in unique_covers if final_status.get(cid) == "ok")
    not_found_total = sum(1 for cid in unique_covers if final_status.get(cid) == "not_found_404")
    error_total = sum(1 for cid in unique_covers if final_status.get(cid) == "error")
    remaining_total = len(unique_covers) - (ok_total + not_found_total + error_total)

    summary = {
        "step": "step3_download_covers",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_unique_covers": len(unique_covers),
        "session_attempted": len(pending),
        "session_counts": session_counts,
        "cumulative_counts": {
            "ok": ok_total,
            "not_found_404": not_found_total,
            "error": error_total,
            "pending": remaining_total,
        },
    }
    save_json_atomic(paths.interim / "download_summary.json", summary)
    logger.info(
        "Etapa 3 concluida. Acumulado -> ok=%d | 404=%d | erro=%d | pendente=%d",
        ok_total,
        not_found_total,
        error_total,
        remaining_total,
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Define argumentos CLI para download das capas."""
    parser = argparse.ArgumentParser(description="Etapa 3: Download resiliente de capas.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Caminho do dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Caminho do taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Diretorio raiz de dados (sobrescreve YAML/env)")
    parser.add_argument("--max-workers", type=int, default=None, help="Numero de threads de download")
    parser.add_argument("--rps", type=float, default=None, help="Taxa maxima de requisicoes por segundo")
    parser.add_argument("--limit", type=int, default=None, help="Limita quantidade de downloads nesta execucao")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step3(
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        data_dir=args.data_dir,
        max_workers_override=args.max_workers,
        rps_override=args.rps,
        limit=args.limit,
    )
