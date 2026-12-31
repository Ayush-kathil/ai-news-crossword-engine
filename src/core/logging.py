"""Structured logging with automatic secret redaction."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_KEY_VALUE_PATTERN = re.compile(
    r"((?:api[_-]?key|token|secret|password|authorization)\s*[=:]\s*['\"]?)([^\s'\",;]+)",
    re.IGNORECASE,
)
_OPENAI_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts known secret values and credential patterns."""

    def __init__(self, secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(
            s for s in (secrets or ()) if s and len(s) >= 6
        )

    def redact(self, text: str) -> str:
        """Return *text* with all registered secrets and key patterns masked."""
        masked = text
        for secret in self._secrets:
            masked = masked.replace(secret, "[REDACTED]")
        masked = _BEARER_PATTERN.sub(r"\1[REDACTED]", masked)
        masked = _KEY_VALUE_PATTERN.sub(r"\1[REDACTED]", masked)
        masked = _OPENAI_KEY_PATTERN.sub("[REDACTED]", masked)
        return masked

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self.redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact(a) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    secrets: Iterable[str] | None = None,
) -> logging.Logger:
    """Configure root package logger with secret redaction."""
    logger = logging.getLogger("crossword_engine")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    redactor = SecretRedactingFilter(secrets=secrets)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redactor)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the package namespace."""
    return logging.getLogger(f"crossword_engine.{name}")
