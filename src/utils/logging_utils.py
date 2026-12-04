"""Configuracao padronizada de logs para console e arquivo."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(
    name: str,
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Cria ou reutiliza um logger com formato padronizado em console e arquivo opcional."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Evita duplicar mensagens caso o modulo seja chamado mais de uma vez na mesma sessao.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
