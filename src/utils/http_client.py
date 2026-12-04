"""Cliente HTTP resiliente para a Open Library API com rate limiting e retry."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

LOGGER = logging.getLogger(__name__)

# Codigos HTTP transitorios que justificam nova tentativa com backoff.
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class DownloadResult:
    """Representa o desfecho de um download de imagem para registro no log."""

    ok: bool
    status_code: int | None
    content: bytes | None = None
    error: str | None = None


class RateLimiter:
    """Controla a taxa global de requisicoes entre multiplas threads com suporte a penalidade."""

    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second deve ser maior que zero.")
        self._min_interval = 1.0 / float(requests_per_second)
        self._lock = threading.Lock()
        self._next_allowed_time = 0.0

    def wait(self) -> None:
        """Bloqueia a thread atual ate o proximo slot disponivel com pequeno jitter."""
        with self._lock:
            now = time.monotonic()
            # Pequeno jitter evita sincronizacao artificial de rajadas entre workers.
            jitter = random.uniform(0.0, self._min_interval * 0.15)
            scheduled = max(now, self._next_allowed_time)
            self._next_allowed_time = scheduled + self._min_interval + jitter
            sleep_for = scheduled - now
        if sleep_for > 0:
            time.sleep(sleep_for)

    def penalize(self, wait_seconds: float) -> None:
        """Empurra a janela de todas as threads apos receber 429 ou Retry-After."""
        if wait_seconds <= 0:
            return
        with self._lock:
            target = time.monotonic() + float(wait_seconds)
            if target > self._next_allowed_time:
                self._next_allowed_time = target


def _parse_retry_after(header_value: str | None) -> float | None:
    """Extrai tempo de espera em segundos do header Retry-After quando numerico."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
        return max(0.0, seconds)
    except ValueError:
        return None


class OpenLibraryClient:
    """Encapsula chamadas HTTP a Open Library com User-Agent academico e backoff."""

    def __init__(
        self,
        user_agent: str,
        rate_limit_rps: float = 1.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 5,
        logger: logging.Logger | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.rate_limiter = RateLimiter(rate_limit_rps)
        self.logger = logger or LOGGER
        self._local = threading.local()

    def _get_session(self) -> requests.Session:
        """Mantem uma requests.Session isolada por thread para seguranca em ThreadPool."""
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": self.user_agent})
            self._local.session = session
        return session

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        """Calcula tempo de espera exponencial com jitter respeitando Retry-After."""
        base_wait = min(60.0, (2.0 ** attempt) + random.uniform(0.2, 1.0))
        if retry_after is not None:
            return max(base_wait, min(120.0, retry_after))
        return base_wait

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Executa GET esperando JSON com retries automaticos em falhas transitorias."""
        session = self._get_session()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait()
            try:
                response = session.get(url, params=params, timeout=self.timeout_seconds)
                if response.status_code == 200:
                    return response.json()

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    wait_seconds = self._compute_backoff(attempt, retry_after)
                    self.rate_limiter.penalize(wait_seconds)
                    self.logger.warning(
                        "HTTP %d em %s (tentativa %d/%d). Aguardando %.1fs.",
                        response.status_code,
                        url,
                        attempt + 1,
                        self.max_retries + 1,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                wait_seconds = self._compute_backoff(attempt)
                self.logger.warning(
                    "Erro de rede/JSON em %s (%s). Tentativa %d/%d em %.1fs.",
                    url,
                    exc,
                    attempt + 1,
                    self.max_retries + 1,
                    wait_seconds,
                )
                time.sleep(wait_seconds)

        raise RuntimeError(f"Falha definitiva ao consultar {url}: {last_error}")

    def download_image(self, url: str) -> DownloadResult:
        """Baixa os bytes de uma capa sem repetir em 404 (ausencia esperada com ?default=false)."""
        session = self._get_session()
        last_error: str | None = None
        last_status: int | None = None

        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait()
            try:
                response = session.get(url, timeout=self.timeout_seconds)
                last_status = response.status_code

                if response.status_code == 200:
                    content_type = response.headers.get("Content-Type", "").lower()
                    if content_type and not content_type.startswith("image/"):
                        return DownloadResult(
                            ok=False,
                            status_code=200,
                            error=f"content_type_invalido:{content_type}",
                        )
                    if not response.content:
                        return DownloadResult(
                            ok=False,
                            status_code=200,
                            error="conteudo_vazio",
                        )
                    return DownloadResult(ok=True, status_code=200, content=response.content)

                # 404 com ?default=false indica que a capa nao existe na Open Library.
                if response.status_code == 404:
                    return DownloadResult(ok=False, status_code=404, error="not_found_404")

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    wait_seconds = self._compute_backoff(attempt, retry_after)
                    self.rate_limiter.penalize(wait_seconds)
                    time.sleep(wait_seconds)
                    continue

                return DownloadResult(
                    ok=False,
                    status_code=response.status_code,
                    error=f"http_{response.status_code}",
                )
            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt >= self.max_retries:
                    break
                wait_seconds = self._compute_backoff(attempt)
                time.sleep(wait_seconds)

        return DownloadResult(
            ok=False,
            status_code=last_status,
            error=last_error or "erro_desconhecido",
        )
