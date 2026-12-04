"""Etapa 4: Validacao de integridade, limpeza de placeholders e deduplicacao MD5/pHash."""

from __future__ import annotations

import argparse
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

from src.utils.checkpoint import save_json_atomic
from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_TAXONOMY_PATH,
    image_shard_path,
    load_pipeline_config,
)
from src.utils.logging_utils import setup_logger

# Tabela pre-calculada de contagem de bits para acelerar distancia de Hamming em uint64.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    """Estrutura Union-Find para agrupar componentes conexos de capas duplicadas."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_dominant_color_ratio(rgb_array: np.ndarray) -> float:
    """Calcula a fracao de pixels ocupada pela cor quantizada mais frequente."""
    # Quantiza para 4 bits por canal (4096 cores) para detectar fundos quase uniformes.
    quantized = (rgb_array.astype(np.uint16) >> 4)
    packed = (quantized[:, :, 0] << 8) | (quantized[:, :, 1] << 4) | quantized[:, :, 2]
    counts = np.bincount(packed.ravel())
    total = packed.size
    if total == 0:
        return 1.0
    return float(counts.max() / total)


def _to_rgb_image(img: Image.Image) -> Image.Image:
    """Corrige orientacao EXIF e converte qualquer modo (CMYK, RGBA, P, L) para RGB."""
    transposed = ImageOps.exif_transpose(img)
    has_alpha = transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    )
    if has_alpha:
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    if transposed.mode != "RGB":
        return transposed.convert("RGB")
    return transposed


def validate_and_prepare_image(image_path: Path, cleaning_cfg: dict[str, Any]) -> dict[str, Any]:
    """Valida arquivo de imagem, extrai metricas visuais e computa MD5 e pHash."""
    if not image_path.exists() or image_path.stat().st_size == 0:
        return {"valid": False, "discard_reason": "missing_raw_image"}

    raw_bytes = image_path.read_bytes()
    md5_hash = hashlib.md5(raw_bytes).hexdigest()
    blocked_md5 = set(cleaning_cfg.get("blocked_md5_hashes") or [])
    if md5_hash in blocked_md5:
        return {"valid": False, "discard_reason": "blocked_placeholder_md5", "md5": md5_hash}

    try:
        with Image.open(image_path) as img:
            img.load()
            rgb_img = _to_rgb_image(img)
    except (UnidentifiedImageError, OSError, ValueError):
        return {"valid": False, "discard_reason": "corrupted_image", "md5": md5_hash}

    width, height = rgb_img.size
    min_width = int(cleaning_cfg.get("min_width", 150))
    min_height = int(cleaning_cfg.get("min_height", 200))
    if width < min_width or height < min_height:
        return {
            "valid": False,
            "discard_reason": "low_resolution",
            "md5": md5_hash,
            "width": width,
            "height": height,
        }

    aspect_ratio = width / float(height)
    min_ar = float(cleaning_cfg.get("min_aspect_ratio", 0.45))
    max_ar = float(cleaning_cfg.get("max_aspect_ratio", 1.25))
    if aspect_ratio < min_ar or aspect_ratio > max_ar:
        return {
            "valid": False,
            "discard_reason": "invalid_aspect_ratio",
            "md5": md5_hash,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
        }

    rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    pixel_std = float(rgb_array.std())
    min_pixel_std = float(cleaning_cfg.get("min_pixel_std", 10.0))
    if pixel_std < min_pixel_std:
        return {
            "valid": False,
            "discard_reason": "low_variance_placeholder",
            "md5": md5_hash,
            "width": width,
            "height": height,
            "pixel_std": pixel_std,
        }

    dominant_ratio = compute_dominant_color_ratio(rgb_array)
    max_dom_ratio = float(cleaning_cfg.get("max_dominant_color_ratio", 0.95))
    if dominant_ratio > max_dom_ratio:
        return {
            "valid": False,
            "discard_reason": "monochrome_placeholder",
            "md5": md5_hash,
            "width": width,
            "height": height,
            "pixel_std": pixel_std,
            "dominant_color_ratio": dominant_ratio,
        }

    phash_obj = imagehash.phash(rgb_img)
    phash_hex = str(phash_obj)
    phash_int = int(phash_hex, 16)

    return {
        "valid": True,
        "discard_reason": None,
        "rgb_img": rgb_img,
        "md5": md5_hash,
        "phash_hex": phash_hex,
        "phash_int": phash_int,
        "width": width,
        "height": height,
        "aspect_ratio": round(aspect_ratio, 4),
        "pixel_std": round(pixel_std, 4),
        "dominant_color_ratio": round(dominant_ratio, 4),
    }


def cluster_exact_and_visual_duplicates(
    records: list[dict[str, Any]],
    phash_threshold: int = 6,
) -> list[list[dict[str, Any]]]:
    """Agrupa registros duplicados por MD5 identico ou distancia de Hamming no pHash."""
    n = len(records)
    if n == 0:
        return []

    uf = UnionFind(n)

    # Primeiro passo: une duplicatas exatas pelo hash MD5.
    md5_first_idx: dict[str, int] = {}
    for idx, rec in enumerate(records):
        md5_val = rec.get("md5")
        if not md5_val:
            continue
        if md5_val in md5_first_idx:
            uf.union(idx, md5_first_idx[md5_val])
        else:
            md5_first_idx[md5_val] = idx

    # Segundo passo: une duplicatas visuais via comparacao vetorizada de pHash em blocos.
    if phash_threshold >= 0 and n > 1:
        phashes = np.array([int(rec["phash_int"]) for rec in records], dtype=np.uint64)
        block_size = 512
        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            xor_block = phashes[start:end, None] ^ phashes[None, :]
            byte_view = xor_block.view(np.uint8).reshape(end - start, n, 8)
            distances = _POPCOUNT_LUT[byte_view].sum(axis=-1)
            matches_i, matches_j = np.where(distances <= phash_threshold)
            for local_i, j in zip(matches_i.tolist(), matches_j.tolist()):
                i = start + local_i
                if j > i:
                    uf.union(i, j)

    clusters_map: dict[int, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        root = uf.find(idx)
        clusters_map.setdefault(root, []).append(rec)

    return list(clusters_map.values())


def merge_duplicate_cluster(
    cluster_records: list[dict[str, Any]],
    classes: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Seleciona a melhor capa do cluster e aplica OR logico nos rotulos multi-label."""
    # Prioriza imagem de maior area; desempata por work_key para determinismo total.
    ordered = sorted(
        cluster_records,
        key=lambda r: (-(int(r["width"]) * int(r["height"])), str(r["work_key"])),
    )
    canonical = dict(ordered[0])

    # Faz a uniao (OR logico) de todas as classes presentes no cluster duplicado.
    merged_labels: dict[str, int] = {}
    for cls in classes:
        merged_labels[cls] = int(any(int(rec.get(cls, 0)) == 1 for rec in ordered))
    canonical.update(merged_labels)
    canonical["num_labels"] = sum(merged_labels.values())
    canonical["merged_work_keys"] = "|".join(str(r["work_key"]) for r in ordered)
    canonical["merged_cluster_size"] = len(ordered)

    dropped_records: list[dict[str, Any]] = []
    canonical_md5 = canonical.get("md5")
    for dup in ordered[1:]:
        dup_copy = dict(dup)
        if dup_copy.get("md5") == canonical_md5:
            dup_copy["discard_reason"] = "duplicate_exact_md5"
        else:
            dup_copy["discard_reason"] = "duplicate_visual_phash"
        dup_copy["merged_into_work_key"] = canonical["work_key"]
        dropped_records.append(dup_copy)

    return canonical, dropped_records


def _save_clean_jpeg(rgb_img: Image.Image, target_path: Path, quality: int) -> None:
    """Salva a imagem normalizada em RGB/JPEG de forma atomica."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    rgb_img.save(tmp_path, format="JPEG", quality=int(quality), optimize=True)
    os.replace(tmp_path, target_path)


def run_step4(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Valida todas as imagens baixadas, limpa placeholders/duplicatas e gera auditoria."""
    config, taxonomy, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step4_validate_clean", paths.logs / "step4_validate_clean.log")

    consolidated_path = paths.interim / "consolidated_works.parquet"
    if not consolidated_path.exists():
        raise FileNotFoundError(f"Arquivo da Etapa 2 nao encontrado: {consolidated_path}")

    classes: list[str] = list(taxonomy["classes"])
    cleaning_cfg = config["cleaning"]
    buckets = int(config["download"].get("shard_buckets", 100))
    jpeg_quality = int(cleaning_cfg.get("output_jpeg_quality", 95))
    phash_threshold = int(cleaning_cfg.get("phash_hamming_threshold", 6))

    df = pd.read_parquet(consolidated_path)
    records = df.to_dict(orient="records")

    # Cache por cover_i evita reabrir o mesmo arquivo quando duas obras compartilham cover_i.
    cover_cache: dict[int, dict[str, Any]] = {}
    valid_records: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for rec in tqdm(records, desc="Validando imagens"):
        cover_id = int(rec["cover_i"])
        if cover_id not in cover_cache:
            raw_path = image_shard_path(paths.images_raw, cover_id, buckets=buckets)
            cover_cache[cover_id] = validate_and_prepare_image(raw_path, cleaning_cfg=cleaning_cfg)

        validation = cover_cache[cover_id]
        if not validation["valid"]:
            audit_rows.append(
                {
                    "work_key": rec["work_key"],
                    "cover_i": cover_id,
                    "status": "discarded",
                    "discard_reason": validation["discard_reason"],
                    "merged_into_work_key": "",
                    "width": validation.get("width"),
                    "height": validation.get("height"),
                    "md5": validation.get("md5", ""),
                    "phash": "",
                }
            )
            continue

        enriched = dict(rec)
        enriched["md5"] = validation["md5"]
        enriched["phash_hex"] = validation["phash_hex"]
        enriched["phash_int"] = validation["phash_int"]
        enriched["width"] = validation["width"]
        enriched["height"] = validation["height"]
        enriched["aspect_ratio"] = validation["aspect_ratio"]
        enriched["pixel_std"] = validation["pixel_std"]
        enriched["dominant_color_ratio"] = validation["dominant_color_ratio"]
        valid_records.append(enriched)

    logger.info(
        "Obras com imagem tecnicamente valida antes da deduplicacao: %d / %d",
        len(valid_records),
        len(records),
    )

    clusters = cluster_exact_and_visual_duplicates(valid_records, phash_threshold=phash_threshold)
    cleaned_records: list[dict[str, Any]] = []

    for cluster in tqdm(clusters, desc="Consolidando duplicatas e salvando capas limpas"):
        canonical, dropped = merge_duplicate_cluster(cluster, classes=classes)
        cid = int(canonical["cover_i"])
        clean_path = image_shard_path(paths.images_clean, cid, buckets=buckets)

        if not clean_path.exists():
            # Garante que a imagem RGB em cache seja gravada em images/clean.
            rgb_img = cover_cache[cid].get("rgb_img")
            if rgb_img is None:
                raw_path = image_shard_path(paths.images_raw, cid, buckets=buckets)
                recheck = validate_and_prepare_image(raw_path, cleaning_cfg=cleaning_cfg)
                rgb_img = recheck["rgb_img"]
            _save_clean_jpeg(rgb_img, clean_path, quality=jpeg_quality)

        canonical["clean_image_relpath"] = clean_path.relative_to(paths.base).as_posix()
        # Converte phash_int para string antes de salvar em Parquet para evitar overflow de int64 assinado.
        canonical_out = dict(canonical)
        canonical_out.pop("phash_int", None)
        cleaned_records.append(canonical_out)

        audit_rows.append(
            {
                "work_key": canonical["work_key"],
                "cover_i": cid,
                "status": "kept",
                "discard_reason": "",
                "merged_into_work_key": "",
                "width": canonical["width"],
                "height": canonical["height"],
                "md5": canonical["md5"],
                "phash": canonical["phash_hex"],
            }
        )

        for dup in dropped:
            audit_rows.append(
                {
                    "work_key": dup["work_key"],
                    "cover_i": int(dup["cover_i"]),
                    "status": "discarded",
                    "discard_reason": dup["discard_reason"],
                    "merged_into_work_key": dup["merged_into_work_key"],
                    "width": dup["width"],
                    "height": dup["height"],
                    "md5": dup["md5"],
                    "phash": dup["phash_hex"],
                }
            )

    cleaned_df = pd.DataFrame(cleaned_records).sort_values("work_key").reset_index(drop=True)
    cleaned_df.to_parquet(paths.interim / "cleaned_works.parquet", index=False)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(paths.interim / "cleaning_audit.csv", index=False, encoding="utf-8")

    discard_breakdown = (
        audit_df[audit_df["status"] == "discarded"]["discard_reason"].value_counts().to_dict()
        if not audit_df.empty
        else {}
    )
    class_counts = {cls: int(cleaned_df[cls].sum()) for cls in classes} if not cleaned_df.empty else {}

    summary = {
        "step": "step4_validate_clean",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_works": len(records),
        "valid_before_dedup": len(valid_records),
        "final_clean_images": len(cleaned_df),
        "total_discarded": int((audit_df["status"] == "discarded").sum()) if not audit_df.empty else 0,
        "discard_reasons": {str(k): int(v) for k, v in discard_breakdown.items()},
        "class_counts": class_counts,
    }
    save_json_atomic(paths.interim / "cleaning_summary.json", summary)
    logger.info(
        "Etapa 4 concluida. Imagens finais limpas: %d (descartadas: %d)",
        summary["final_clean_images"],
        summary["total_discarded"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Define argumentos CLI para validacao e limpeza de imagens."""
    parser = argparse.ArgumentParser(description="Etapa 4: Validacao, limpeza e deduplicacao.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Caminho do dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Caminho do taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Diretorio raiz de dados (sobrescreve YAML/env)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step4(config_path=args.config, taxonomy_path=args.taxonomy, data_dir=args.data_dir)
