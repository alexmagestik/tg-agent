"""Logging helpers: human-readable log + structured JSONL action log."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from .config import Settings, get_settings

_SECRET_KEY_RE = re.compile(r"(authorization|api[-_]?key|token|secret|password|cookie)", re.IGNORECASE)
_SECRET_VALUE_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|\d{6,}:[A-Za-z0-9_-]{20,})"
)
_MAX_LOG_STRING = 4000


def mask_secret(value: str, keep: int = 4) -> str:
    """Return a safe representation of a secret for diagnostics."""
    if not value:
        return "<не задан>"
    if len(value) <= keep * 2:
        return "***"
    return f"{value[:keep]}...{value[-keep:]}"


def _sanitize(value: Any, depth: int = 0) -> Any:
    """Redact secrets and trim very long values before writing to the action log."""
    if depth > 6:
        return "<...>"
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            if _SECRET_KEY_RE.search(str(key)):
                clean[str(key)] = "***"
            else:
                clean[str(key)] = _sanitize(item, depth + 1)
        return clean
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth + 1) for item in value[:50]]
    if isinstance(value, str):
        value = _SECRET_VALUE_RE.sub("***", value)
        if len(value) > _MAX_LOG_STRING:
            return value[:_MAX_LOG_STRING] + f"... <обрезано, всего {len(value)} символов>"
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _sanitize(str(value), depth + 1)


class ActionLogger:
    """Thread-safe append-only structured log of every agent action."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._logger = logging.getLogger("agent.actions")

    def event(self, event: str, **data: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            **data,
        }
        sanitized = _sanitize(record)
        try:
            line = json.dumps(sanitized, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            line = json.dumps({"ts": record["ts"], "event": event, "error": "serialization failed"})
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        self._logger.info("%s %s", event, _short_summary(sanitized))


def _short_summary(record: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("chat_id", "tool", "name", "status", "error", "elapsed"):
        if key in record and record[key] not in (None, ""):
            parts.append(f"{key}={record[key]}")
    for key in ("text", "query", "url", "path", "city", "command", "answer"):
        if key in record and isinstance(record[key], str):
            snippet = record[key].replace("\n", " ")[:120]
            parts.append(f"{key}={snippet!r}")
    return " | ".join(parts)


_action_logger: ActionLogger | None = None
_action_logger_lock = threading.Lock()


def get_action_log(settings: Settings | None = None) -> ActionLogger:
    global _action_logger
    if _action_logger is None:
        with _action_logger_lock:
            if _action_logger is None:
                cfg = settings or get_settings()
                _action_logger = ActionLogger(cfg.actions_file)
    return _action_logger


def setup_logging(settings: Settings | None = None, debug: bool = False) -> logging.Logger:
    cfg = settings or get_settings()
    level = logging.DEBUG if debug else getattr(logging, cfg.log_level, logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers when setup_logging is called more than once.
    if not any(getattr(handler, "_tg_agent_console", False) for handler in root.handlers):
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        console._tg_agent_console = True  # type: ignore[attr-defined]
        root.addHandler(console)

    if not any(getattr(handler, "_tg_agent_file", False) for handler in root.handlers):
        file_handler = RotatingFileHandler(
            cfg.log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        file_handler._tg_agent_file = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)

    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "httpcore2",
        "openai",
        "telegram",
        "urllib3",
        "primp",
        "ddgs",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("agent")
