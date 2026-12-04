"""Application configuration loaded from .env / environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int, minimum: int = 0, maximum: int = 10_000) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, minimum: float = 0.0, maximum: float = 2.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def _parse_ids(raw: str) -> frozenset[int]:
    result: set[int] = set()
    for chunk in re.split(r"[,\s]+", raw.strip()):
        if not chunk:
            continue
        try:
            result.add(int(chunk))
        except ValueError:
            continue
    return frozenset(result)


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    workspace_dir: Path = field(default_factory=lambda: _env_path("WORKSPACE_DIR", BASE_DIR / "workspace"))
    data_dir: Path = field(default_factory=lambda: _env_path("DATA_DIR", BASE_DIR / "data"))
    logs_dir: Path = field(default_factory=lambda: _env_path("LOGS_DIR", BASE_DIR / "logs"))
    memory_file: Path = field(
        default_factory=lambda: _env_path("MEMORY_FILE", BASE_DIR / "data" / "memory.json")
    )
    log_file: Path = field(
        default_factory=lambda: _env_path("LOG_FILE", BASE_DIR / "logs" / "agent.log")
    )
    actions_file: Path = field(
        default_factory=lambda: _env_path("ACTIONS_FILE", BASE_DIR / "logs" / "actions.jsonl")
    )

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini")
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "").strip())
    bot_token: str = field(default_factory=lambda: os.getenv("BOT_TOKEN", "").strip())
    allowed_telegram_ids: frozenset[int] = field(
        default_factory=lambda: _parse_ids(os.getenv("ALLOWED_TELEGRAM_IDS", ""))
    )

    temperature: float = field(default_factory=lambda: _env_float("AGENT_TEMPERATURE", 0.2))
    summary_model: str = field(
        default_factory=lambda: os.getenv("SUMMARY_MODEL", "").strip()
    )
    summary_enabled: bool = field(default_factory=lambda: _env_bool("SUMMARY_ENABLED", True))
    max_history_messages: int = field(default_factory=lambda: _env_int("MAX_HISTORY_MESSAGES", 12, 2, 100))
    max_agent_iterations: int = field(default_factory=lambda: _env_int("MAX_AGENT_ITERATIONS", 10, 2, 50))
    max_messages_per_chat: int = field(default_factory=lambda: _env_int("MAX_MESSAGES_PER_CHAT", 400, 20, 10_000))
    openai_timeout: int = field(default_factory=lambda: _env_int("OPENAI_TIMEOUT", 90, 10, 300))

    http_timeout: int = field(default_factory=lambda: _env_int("HTTP_TIMEOUT", 20, 3, 120))
    terminal_timeout: int = field(default_factory=lambda: _env_int("TERMINAL_TIMEOUT", 15, 2, 60))
    allow_private_http: bool = field(default_factory=lambda: _env_bool("ALLOW_PRIVATE_HTTP", False))

    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO")

    @property
    def summarizer_model(self) -> str:
        return self.summary_model or self.openai_model

    @property
    def config_errors(self) -> list[str]:
        errors: list[str] = []
        if not self.openai_api_key or self.openai_api_key.startswith("sk-..."):
            errors.append("OPENAI_API_KEY не задан в .env")
        if not self.bot_token or ":" not in self.bot_token:
            errors.append("BOT_TOKEN не задан в .env (нужен токен от @BotFather)")
        return errors

    def ensure_directories(self) -> None:
        for directory in (self.workspace_dir, self.data_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.actions_file.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
