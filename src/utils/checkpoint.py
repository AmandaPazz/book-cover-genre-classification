"""Leitura e escrita segura de checkpoints em JSON e registros em JSONL."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

LOGGER = logging.getLogger(__name__)


def load_json(path: str | Path, default: Any = None) -> Any:
    """Carrega um arquivo JSON se existir; caso contrario retorna o valor padrao."""
    file_path = Path(path)
    if not file_path.exists():
        return default
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json_atomic(path: str | Path, payload: Any) -> None:
    """Grava JSON via arquivo temporario e os.replace para evitar corrupcao em quedas."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    # os.replace garante substituicao atomica no mesmo sistema de arquivos.
    os.replace(tmp_path, target)


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Acrescenta registros em formato JSONL e retorna quantas linhas foram gravadas."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("a", encoding="utf-8") as handle:
        for record in records:
            line = json.dumps(record, ensure_ascii=False)
            handle.write(line + "\n")
            count += 1
        handle.flush()
    return count


def iter_jsonl(path: str | Path, logger: logging.Logger | None = None) -> Iterator[dict[str, Any]]:
    """Itera sobre linhas de um JSONL ignorando eventual linha final truncada por queda."""
    file_path = Path(path)
    if not file_path.exists():
        return

    log = logger or LOGGER
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                # Se a sessao do Colab cair no meio da escrita, a ultima linha pode ficar incompleta.
                log.warning(
                    "Linha %d ignorada em %s por JSON invalido (%s).",
                    line_number,
                    file_path,
                    exc,
                )
