"""Carregamento de configuracoes YAML e resolucao centralizada de caminhos."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Caminhos padrao relativos a raiz do repositorio.
DEFAULT_CONFIG_PATH = Path("configs/dataset_config.yaml")
DEFAULT_TAXONOMY_PATH = Path("configs/taxonomy_rules.yaml")


@dataclass(frozen=True)
class DataPaths:
    """Agrupa todos os diretorios de entrada e saida do pipeline sob um diretorio base."""

    base: Path
    raw_metadata: Path
    interim: Path
    images_raw: Path
    images_clean: Path
    processed: Path
    logs: Path

    @classmethod
    def from_base(cls, base_dir: str | Path) -> "DataPaths":
        """Constroi toda a arvore de pastas a partir do diretorio base escolhido."""
        root = Path(base_dir).expanduser()
        return cls(
            base=root,
            raw_metadata=root / "raw" / "metadata",
            interim=root / "interim",
            images_raw=root / "images" / "raw",
            images_clean=root / "images" / "clean",
            processed=root / "processed",
            logs=root / "logs",
        )

    def ensure_dirs(self) -> None:
        """Garante que todas as pastas de trabalho existam antes de gravar arquivos."""
        for folder in (
            self.base,
            self.raw_metadata,
            self.interim,
            self.images_raw,
            self.images_clean,
            self.processed,
            self.logs,
        ):
            folder.mkdir(parents=True, exist_ok=True)


def image_shard_path(root: Path, cover_id: int, buckets: int = 100, ext: str = ".jpg") -> Path:
    """Retorna o caminho shardeado em subpastas (ex: 00/12345.jpg) para evitar pastas gigantes."""
    # O modulo por buckets distribui uniformemente os arquivos entre 00 e 99.
    bucket = int(cover_id) % int(buckets)
    width = len(str(max(buckets - 1, 0)))
    shard_name = f"{bucket:0{width}d}"
    return root / shard_name / f"{int(cover_id)}{ext}"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Le um arquivo YAML e valida que o conteudo raiz e um dicionario."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo de configuracao nao encontrado: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuracao invalida em {file_path}: esperado mapeamento YAML.")
    return data


def resolve_data_dir(config: dict[str, Any], data_dir_override: str | Path | None = None) -> Path:
    """Resolve o diretorio de dados na ordem: CLI override > TASI_DATA_DIR > YAML."""
    if data_dir_override is not None and str(data_dir_override).strip():
        return Path(data_dir_override).expanduser()
    env_dir = os.environ.get("TASI_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    yaml_dir = config.get("paths", {}).get("data_dir", "data")
    return Path(yaml_dir).expanduser()


def load_pipeline_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH,
    data_dir_override: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], DataPaths]:
    """Carrega configuracao principal, regras de taxonomia e estrutura de diretorios."""
    config = load_yaml(config_path)
    taxonomy = load_yaml(taxonomy_path)
    data_dir = resolve_data_dir(config, data_dir_override=data_dir_override)
    paths = DataPaths.from_base(data_dir)
    paths.ensure_dirs()
    return config, taxonomy, paths
