"""Etapa 5: Split estratificado multi-label agrupado por autor e relatorio cientifico."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from src.pipeline.step2b_select_single_label import single_label_genres
from src.utils.checkpoint import load_json, save_json_atomic
from src.utils.config import DEFAULT_CONFIG_PATH, DEFAULT_TAXONOMY_PATH, load_pipeline_config
from src.utils.logging_utils import setup_logger

SPLIT_NAMES = ("train", "val", "test")


def assign_author_groups(
    df: pd.DataFrame,
    group_by_author: bool = True,
    generic_authors: list[str] | None = None,
) -> pd.Series:
    """Atribui um identificador de grupo por autor (ou por obra quando autor ausente/generico)."""
    if not group_by_author:
        return df["work_key"].astype(str).map(lambda wk: f"work:{wk}")

    generic_set = {str(item).strip().lower() for item in (generic_authors or [])}
    groups: list[str] = []
    for row in df.itertuples(index=False):
        author_key = str(getattr(row, "primary_author_key", "") or "").strip()
        author_name = str(getattr(row, "primary_author_name", "") or "").strip().lower()
        work_key = str(getattr(row, "work_key"))

        if author_key and author_key.lower() not in generic_set and author_name not in generic_set:
            groups.append(f"author:{author_key}")
        else:
            groups.append(f"work:{work_key}")

    return pd.Series(groups, index=df.index, dtype="object")


def group_iterative_multilabel_split(
    groups: np.ndarray | list[str],
    labels_matrix: np.ndarray,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> np.ndarray:
    """Executa estratificacao iterativa multi-label preservando grupos inteiros sem vazamento."""
    ratios_arr = np.asarray(ratios, dtype=float)
    if ratios_arr.shape != (3,) or not np.isclose(ratios_arr.sum(), 1.0, atol=1e-4):
        raise ValueError(f"Proporcoes invalidas para split (devem somar 1.0): {ratios}")

    n_samples, n_classes = labels_matrix.shape
    groups_arr = np.asarray(groups, dtype=object)
    unique_groups, inverse_idx = np.unique(groups_arr, return_inverse=True)
    n_groups = len(unique_groups)

    if n_groups < 3:
        raise ValueError("Sao necessarios pelo menos 3 grupos distintos para dividir em train/val/test.")

    # Agrega contagens positivas e tamanho total por grupo.
    group_counts = np.zeros((n_groups, n_classes), dtype=np.int64)
    group_sizes = np.zeros(n_groups, dtype=np.int64)
    np.add.at(group_counts, inverse_idx, labels_matrix.astype(np.int64))
    np.add.at(group_sizes, inverse_idx, 1)

    desired_samples = ratios_arr * float(n_samples)
    total_per_class = labels_matrix.sum(axis=0).astype(float)
    desired_per_class = np.outer(ratios_arr, total_per_class)

    rng = np.random.default_rng(seed)
    unassigned = np.ones(n_groups, dtype=bool)
    group_split = np.full(n_groups, -1, dtype=np.int64)

    while np.any(unassigned):
        remaining_group_idxs = np.where(unassigned)[0]
        remaining_class_totals = group_counts[remaining_group_idxs].sum(axis=0)
        positive_classes = np.where(remaining_class_totals > 0)[0]

        if len(positive_classes) == 0:
            # Caso nao restem rotulos positivos, aloca pelo saldo de amostras.
            chosen_group = int(remaining_group_idxs[0])
            best_split = int(np.argmax(desired_samples))
        else:
            # Escolhe a classe mais rara entre os grupos ainda nao alocados (Sechidis et al.).
            min_count = remaining_class_totals[positive_classes].min()
            rarest_candidates = positive_classes[remaining_class_totals[positive_classes] == min_count]
            target_cls = int(rng.choice(rarest_candidates))

            eligible = remaining_group_idxs[group_counts[remaining_group_idxs, target_cls] > 0]
            # Seleciona grupo que ajuda a preencher a classe rara sem estourar splits pequenos.
            best_split = int(np.argmax(desired_per_class[:, target_cls]))
            max_need = desired_per_class[best_split, target_cls]
            tied_splits = np.where(np.isclose(desired_per_class[:, target_cls], max_need))[0]
            if len(tied_splits) > 1:
                best_split = int(tied_splits[np.argmax(desired_samples[tied_splits])])

            # Prioriza grupos menores quando faltam poucas amostras, evitando overshoot em val/test.
            target_remaining = max(1.0, desired_per_class[best_split, target_cls])
            fit_scores = -np.abs(group_counts[eligible, target_cls] - min(target_remaining, group_counts[eligible, target_cls].max()))
            best_score = fit_scores.max()
            best_candidates = eligible[np.isclose(fit_scores, best_score)]
            chosen_group = int(rng.choice(best_candidates))

        group_split[chosen_group] = best_split
        unassigned[chosen_group] = False
        desired_samples[best_split] -= group_sizes[chosen_group]
        desired_per_class[best_split] -= group_counts[chosen_group]

    split_idx_per_sample = group_split[inverse_idx]
    return np.array([SPLIT_NAMES[idx] for idx in split_idx_per_sample], dtype=object)


def _standard_iterative_split(
    labels_matrix: np.ndarray,
    ratios: tuple[float, float, float],
    seed: int,
) -> np.ndarray:
    """Aplica iterative-stratification padrao quando group_by_author esta desabilitado."""
    train_ratio, val_ratio, test_ratio = ratios
    n_samples = labels_matrix.shape[0]
    indices = np.arange(n_samples)

    splitter_1 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
    )
    train_idx, temp_idx = next(splitter_1.split(indices, labels_matrix))

    relative_test = test_ratio / (val_ratio + test_ratio)
    splitter_2 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=relative_test,
        random_state=seed + 1,
    )
    val_rel, test_rel = next(splitter_2.split(temp_idx, labels_matrix[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    assigned = np.empty(n_samples, dtype=object)
    assigned[train_idx] = "train"
    assigned[val_idx] = "val"
    assigned[test_idx] = "test"
    return assigned


def drop_and_balance_single_label(
    df: pd.DataFrame,
    classes: list[str],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop rows that are not exactly one class, then downsample every class to the smallest one."""
    # Step 4 merges labels of duplicate covers, so a row can end up with more than one class.
    single = df[df[classes].sum(axis=1) == 1].copy()
    single["label"] = single[classes].idxmax(axis=1)
    counts_before = {c: int((single["label"] == c).sum()) for c in classes}
    target = min(counts_before.values())

    shuffled = single.sort_values("work_key").sample(frac=1, random_state=seed)
    balanced = shuffled.groupby("label").head(target).sort_values("work_key").reset_index(drop=True)

    info = {
        "dropped_not_single_label": int(len(df) - len(single)),
        "counts_before_balancing": counts_before,
        "counts_after_balancing": {c: int((balanced["label"] == c).sum()) for c in classes},
    }
    return balanced, info


def verify_split_integrity(
    df: pd.DataFrame,
    classes: list[str],
    group_by_author: bool = True,
) -> dict[str, Any]:
    """Audita ausencia de vazamento entre splits e cobertura das classes."""
    splits_present = set(df["split"].unique())
    if not splits_present.issubset(set(SPLIT_NAMES)):
        raise AssertionError(f"Splits invalidos encontrados: {splits_present}")

    def _intersection_count(col: str) -> int:
        if col not in df.columns:
            return 0
        sets_by_split = []
        for sp in SPLIT_NAMES:
            vals = set(df.loc[df["split"] == sp, col].dropna().astype(str))
            vals.discard("")
            sets_by_split.append(vals)
        return (
            len(sets_by_split[0] & sets_by_split[1])
            + len(sets_by_split[0] & sets_by_split[2])
            + len(sets_by_split[1] & sets_by_split[2])
        )

    work_key_overlap = _intersection_count("work_key")
    md5_overlap = _intersection_count("md5")
    phash_overlap = _intersection_count("phash_hex")
    group_overlap = _intersection_count("split_group_id") if group_by_author else 0

    if any(x > 0 for x in (work_key_overlap, md5_overlap, phash_overlap, group_overlap)):
        raise AssertionError(
            "Vazamento de dados detectado entre splits: "
            f"work_key={work_key_overlap}, md5={md5_overlap}, "
            f"phash={phash_overlap}, group={group_overlap}"
        )

    missing_classes_per_split: dict[str, list[str]] = {}
    for sp in SPLIT_NAMES:
        sub = df[df["split"] == sp]
        missing = [cls for cls in classes if int(sub[cls].sum()) == 0]
        if missing:
            missing_classes_per_split[sp] = missing

    return {
        "zero_leakage_verified": True,
        "work_key_overlap": work_key_overlap,
        "md5_overlap": md5_overlap,
        "phash_overlap": phash_overlap,
        "group_overlap": group_overlap,
        "missing_classes_per_split": missing_classes_per_split,
    }


def _build_markdown_report(report: dict[str, Any], classes: list[str]) -> str:
    """Formata o relatorio cientifico em Markdown pronto para leitura e artigo."""
    lines: list[str] = [
        "# Relatorio do Dataset Multi-label de Capas de Livros (TASI)",
        "",
        f"- Gerado em: `{report['generated_at']}`",
        f"- Janela temporal: `{report['year_range'][0]} a {report['year_range'][1]}`",
        f"- Idioma filtrado: `{report['language']}`",
        f"- Seed do split: `{report['split_config']['seed']}` | Agrupado por autor: `{report['split_config']['group_by_author']}`",
        "",
        "## 1. Funil de Coleta e Limpeza",
        "",
        "| Etapa | Descricao | Contagem |",
        "| :--- | :--- | ---: |",
    ]
    funnel = report["funnel"]
    lines.append(f"| Etapa 1 | Registros coletados (soma por classe) | {funnel.get('step1_raw_records', 'N/A')} |")
    lines.append(f"| Etapa 2 | Obras unicas apos consolidacao | {funnel.get('step2_unique_works_retained', 'N/A')} |")
    lines.append(f"| Etapa 3 | Capas baixadas com sucesso | {funnel.get('step3_downloaded_ok', 'N/A')} |")
    lines.append(f"| Etapa 3 | Capas ausentes (404) | {funnel.get('step3_not_found_404', 'N/A')} |")
    lines.append(f"| Etapa 4 | Imagens validas antes da deduplicacao | {funnel.get('step4_valid_before_dedup', 'N/A')} |")
    lines.append(f"| Etapa 5 | Total final no dataset | {funnel['final_dataset_size']} |")

    lines.extend(["", "## 2. Motivos de Descarte na Etapa 4", "", "| Motivo | Quantidade |", "| :--- | ---: |"])
    discard_reasons = report.get("discard_reasons") or {}
    if discard_reasons:
        for reason, count in sorted(discard_reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("| Nenhum descarte registrado | 0 |")

    lines.extend(
        [
            "",
            "## 3. Distribuicao por Classe e Split (70% / 15% / 15%)",
            "",
            "| Classe | Total | Train | Val | Test | % Train | % Val | % Test | IRLbl |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cls in classes:
        cinfo = report["per_class_distribution"][cls]
        lines.append(
            f"| `{cls}` | {cinfo['total']} | {cinfo['train']} | {cinfo['val']} | {cinfo['test']} | "
            f"{cinfo['pct_train']:.1f}% | {cinfo['pct_val']:.1f}% | {cinfo['pct_test']:.1f}% | {cinfo['irlbl']:.2f} |"
        )

    ml = report["multilabel_metrics"]
    lines.extend(
        [
            "",
            "## 4. Metricas Multi-label e Integridade",
            "",
            f"- Label Cardinality (media de rotulos por capa): `{ml['label_cardinality']:.4f}`",
            f"- Label Density: `{ml['label_density']:.4f}`",
            f"- Capas com 2+ rotulos simultaneos: `{ml['multilabel_samples_count']}` ({ml['multilabel_samples_pct']:.2f}%)",
            f"- Verificacao de zero vazamento: `{report['integrity']['zero_leakage_verified']}`",
        ]
    )
    balancing = report.get("single_label_balancing")
    if balancing:
        lines.extend(
            [
                "",
                "## 5. Single-label Balancing",
                "",
                f"- Rows dropped for not having exactly one class: `{balancing['dropped_not_single_label']}`",
                "",
                "| Class | Before | After |",
                "| :--- | ---: | ---: |",
            ]
        )
        for cls in classes:
            lines.append(
                f"| `{cls}` | {balancing['counts_before_balancing'][cls]} | {balancing['counts_after_balancing'][cls]} |"
            )
    return "\n".join(lines) + "\n"


def run_step5(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Executa o split estratificado multi-label e gera manifest e relatorios finais."""
    config, taxonomy, paths = load_pipeline_config(config_path, taxonomy_path, data_dir_override=data_dir)
    logger = setup_logger("step5_split_and_report", paths.logs / "step5_split_and_report.log")

    cleaned_path = paths.interim / "cleaned_works.parquet"
    if not cleaned_path.exists():
        raise FileNotFoundError(f"Arquivo da Etapa 4 nao encontrado: {cleaned_path}")

    classes: list[str] = list(taxonomy["classes"])
    split_cfg = config["split"]
    ratios = (
        float(split_cfg.get("train_ratio", 0.70)),
        float(split_cfg.get("val_ratio", 0.15)),
        float(split_cfg.get("test_ratio", 0.15)),
    )
    seed = int(split_cfg.get("seed", config["project"].get("seed", 42)))
    group_by_author = bool(split_cfg.get("group_by_author", True))
    generic_authors = list(split_cfg.get("generic_authors") or [])
    label_mode = str(split_cfg.get("label_mode", "multi"))

    df = pd.read_parquet(cleaned_path).sort_values("work_key").reset_index(drop=True)
    if df.empty:
        raise RuntimeError("Nenhuma obra valida encontrada em cleaned_works.parquet.")

    balancing = None
    if label_mode == "single":
        classes = single_label_genres(classes)
        df, balancing = drop_and_balance_single_label(df, classes=classes, seed=seed)
        logger.info("Single-label mode: dropped %d rows, %d per class after balancing",
                    balancing["dropped_not_single_label"], min(balancing["counts_before_balancing"].values()))

    df["split_group_id"] = assign_author_groups(
        df=df,
        group_by_author=group_by_author,
        generic_authors=generic_authors,
    )
    labels_matrix = df[classes].to_numpy(dtype=np.int64)

    if group_by_author:
        df["split"] = group_iterative_multilabel_split(
            groups=df["split_group_id"].to_numpy(),
            labels_matrix=labels_matrix,
            ratios=ratios,
            seed=seed,
        )
    else:
        df["split"] = _standard_iterative_split(
            labels_matrix=labels_matrix,
            ratios=ratios,
            seed=seed,
        )

    integrity = verify_split_integrity(df, classes=classes, group_by_author=group_by_author)

    # Garante caminho relativo padronizado com barra '/' para portabilidade Windows/Colab.
    df["image_relpath"] = df["clean_image_relpath"].astype(str).str.replace("\\", "/", regex=False)

    manifest_cols = [
        "work_key",
        "cover_i",
        "split",
        "image_relpath",
        "title",
        "primary_author_key",
        "primary_author_name",
        "split_group_id",
        "first_publish_year",
        "width",
        "height",
        "md5",
        "phash_hex",
        "source_queries",
        "subject_matched_labels",
        "inherited_labels",
        "num_labels",
        "label",
        *classes,
    ]
    available_cols = [c for c in manifest_cols if c in df.columns]
    manifest_df = df[available_cols].copy()
    manifest_path = paths.processed / "dataset_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")

    # Calcula matriz de coocorrencia 10x10.
    cooccurrence_mat = labels_matrix.T @ labels_matrix
    cooc_df = pd.DataFrame(cooccurrence_mat, index=classes, columns=classes)
    cooc_df.to_csv(paths.processed / "label_cooccurrence.csv", encoding="utf-8")

    # Estatisticas por classe e split + IRLbl.
    class_totals = labels_matrix.sum(axis=0)
    max_class_count = max(1, int(class_totals.max()))
    per_class_dist: dict[str, Any] = {}
    for idx, cls in enumerate(classes):
        total_c = max(1, int(class_totals[idx]))
        tr_c = int(manifest_df.loc[manifest_df["split"] == "train", cls].sum())
        va_c = int(manifest_df.loc[manifest_df["split"] == "val", cls].sum())
        te_c = int(manifest_df.loc[manifest_df["split"] == "test", cls].sum())
        per_class_dist[cls] = {
            "total": int(class_totals[idx]),
            "train": tr_c,
            "val": va_c,
            "test": te_c,
            "pct_train": round(100.0 * tr_c / total_c, 2),
            "pct_val": round(100.0 * va_c / total_c, 2),
            "pct_test": round(100.0 * te_c / total_c, 2),
            "irlbl": round(max_class_count / float(total_c), 4),
        }

    total_samples = len(manifest_df)
    total_positives = int(labels_matrix.sum())
    label_cardinality = total_positives / float(total_samples)
    label_density = label_cardinality / float(len(classes))
    labels_per_sample = labels_matrix.sum(axis=1)
    multilabel_count = int((labels_per_sample >= 2).sum())

    step1_sum = load_json(paths.raw_metadata / "collection_summary.json", default={}) or {}
    step2_sum = load_json(paths.interim / "consolidation_summary.json", default={}) or {}
    step3_sum = load_json(paths.interim / "download_summary.json", default={}) or {}
    step4_sum = load_json(paths.interim / "cleaning_summary.json", default={}) or {}

    year_counts = (
        manifest_df["first_publish_year"].value_counts().sort_index().to_dict()
        if "first_publish_year" in manifest_df.columns
        else {}
    )
    label_count_hist = pd.Series(labels_per_sample).value_counts().sort_index().to_dict()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "year_range": [config["collection"]["year_min"], config["collection"]["year_max"]],
        "language": config["collection"].get("language"),
        "split_config": {
            "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
            "seed": seed,
            "group_by_author": group_by_author,
            "unique_groups": int(manifest_df["split_group_id"].nunique()),
        },
        "split_sample_counts": {
            sp: int((manifest_df["split"] == sp).sum()) for sp in SPLIT_NAMES
        },
        "funnel": {
            "step1_raw_records": step1_sum.get("total_raw_records_across_classes"),
            "step2_unique_works_retained": step2_sum.get("unique_works_retained"),
            "step2_discarded_zero_labels": step2_sum.get("discarded_zero_labels"),
            "step3_downloaded_ok": (step3_sum.get("cumulative_counts") or {}).get("ok"),
            "step3_not_found_404": (step3_sum.get("cumulative_counts") or {}).get("not_found_404"),
            "step3_errors": (step3_sum.get("cumulative_counts") or {}).get("error"),
            "step4_valid_before_dedup": step4_sum.get("valid_before_dedup"),
            "final_dataset_size": total_samples,
        },
        "discard_reasons": step4_sum.get("discard_reasons", {}),
        "per_class_distribution": per_class_dist,
        "multilabel_metrics": {
            "label_cardinality": round(label_cardinality, 4),
            "label_density": round(label_density, 4),
            "multilabel_samples_count": multilabel_count,
            "multilabel_samples_pct": round(100.0 * multilabel_count / total_samples, 2),
            "labels_per_sample_histogram": {str(k): int(v) for k, v in label_count_hist.items()},
        },
        "year_distribution": {str(k): int(v) for k, v in year_counts.items()},
        "integrity": integrity,
    }
    if balancing is not None:
        report["single_label_balancing"] = balancing

    save_json_atomic(paths.processed / "dataset_report.json", report)
    markdown_report = _build_markdown_report(report, classes=classes)
    (paths.processed / "dataset_report.md").write_text(markdown_report, encoding="utf-8")

    logger.info(
        "Etapa 5 concluida. Total=%d (train=%d, val=%d, test=%d) | Cardinality=%.3f",
        total_samples,
        report["split_sample_counts"]["train"],
        report["split_sample_counts"]["val"],
        report["split_sample_counts"]["test"],
        label_cardinality,
    )
    return report


def parse_args() -> argparse.Namespace:
    """Define argumentos CLI para geracao do split estratificado e relatorio."""
    parser = argparse.ArgumentParser(description="Etapa 5: Split estratificado multi-label e relatorio.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Caminho do dataset_config.yaml")
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH), help="Caminho do taxonomy_rules.yaml")
    parser.add_argument("--data-dir", default=None, help="Diretorio raiz de dados (sobrescreve YAML/env)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_step5(config_path=args.config, taxonomy_path=args.taxonomy, data_dir=args.data_dir)
