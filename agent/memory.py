"""Persistent conversation memory stored in JSON (memory.json)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import get_settings

logger = logging.getLogger("agent.memory")

MEMORY_VERSION = 1
MAX_SUMMARY_CHARS = 4000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """Thread-safe JSON memory with atomic writes.

    The file contains one record per Telegram chat (or the CLI session) with a
    rolling summary and the most recent messages.
    """

    def __init__(
        self,
        path: Path | None = None,
        max_messages_per_chat: int = 400,
    ) -> None:
        cfg = get_settings()
        self.path = (path or cfg.memory_file).resolve()
        self.max_messages_per_chat = max_messages_per_chat
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._empty_data()
        self._load()

    @staticmethod
    def _empty_data() -> dict[str, Any]:
        return {
            "version": MEMORY_VERSION,
            "created_at": _now(),
            "updated_at": _now(),
            "chats": {},
        }

    # ------------------------------------------------------------------ load/save
    def _load(self) -> None:
        if not self.path.exists():
            self._save_locked()
            return
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict) or not isinstance(data.get("chats"), dict):
                raise ValueError("неверная структура memory.json")
            data.setdefault("version", MEMORY_VERSION)
            data.setdefault("created_at", _now())
            data.setdefault("updated_at", _now())
            self._data = data
        except Exception as exc:  # noqa: BLE001 - we want to recover from any corruption
            backup = self.path.with_name(
                f"{self.path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
            try:
                self.path.replace(backup)
                logger.warning("memory.json повреждён (%s), резервная копия: %s", exc, backup)
            except OSError:
                logger.warning("memory.json повреждён (%s), начинаю с пустой памяти", exc)
            self._data = self._empty_data()
            self._save_locked()

    def _save_locked(self) -> None:
        self._data["updated_at"] = _now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    # ------------------------------------------------------------------ chats
    def _ensure_chat_locked(
        self, chat_id: str, meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        chats = self._data.setdefault("chats", {})
        chat = chats.get(chat_id)
        if chat is None:
            chat = {
                "chat_id": chat_id,
                "title": (meta or {}).get("title") or f"chat {chat_id}",
                "created_at": _now(),
                "updated_at": _now(),
                "summary": "",
                "turns": 0,
                "messages": [],
            }
            chats[chat_id] = chat
        elif meta:
            title = meta.get("title")
            if title:
                chat["title"] = title
        return chat

    def ensure_chat(self, chat_id: str | int, meta: dict[str, Any] | None = None) -> None:
        chat_id = str(chat_id)
        with self._lock:
            self._ensure_chat_locked(chat_id, meta)
            self._save_locked()

    def get_chat(self, chat_id: str | int) -> dict[str, Any] | None:
        chat_id = str(chat_id)
        with self._lock:
            chat = self._data.get("chats", {}).get(chat_id)
            return json.loads(json.dumps(chat, ensure_ascii=False)) if chat else None

    def get_summary(self, chat_id: str | int) -> str:
        chat_id = str(chat_id)
        with self._lock:
            chat = self._data.get("chats", {}).get(chat_id)
            return (chat or {}).get("summary", "") or ""

    def get_recent_messages(self, chat_id: str | int, limit: int | None = None) -> list[dict[str, str]]:
        chat_id = str(chat_id)
        with self._lock:
            chat = self._data.get("chats", {}).get(chat_id)
            if not chat:
                return []
            messages = chat.get("messages", [])
            if limit is not None and limit > 0:
                messages = messages[-limit:]
            return [
                {"role": item.get("role", "user"), "content": item.get("content", "")}
                for item in messages
                if item.get("role") in {"user", "assistant"} and item.get("content")
            ]

    def add_turn(
        self,
        chat_id: str | int,
        user_text: str,
        assistant_text: str,
        *,
        summary: str | None = None,
        tools_used: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        chat_id = str(chat_id)
        now = _now()
        with self._lock:
            chat = self._ensure_chat_locked(chat_id, meta)
            chat["messages"].append({"role": "user", "content": user_text, "ts": now})
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_text,
                "ts": now,
            }
            if tools_used:
                assistant_message["tools"] = tools_used
            chat["messages"].append(assistant_message)

            if len(chat["messages"]) > self.max_messages_per_chat:
                chat["messages"] = chat["messages"][-self.max_messages_per_chat :]

            if summary is not None:
                chat["summary"] = summary.strip()[:MAX_SUMMARY_CHARS]
            chat["turns"] = int(chat.get("turns", 0)) + 1
            chat["updated_at"] = now
            self._save_locked()

    def set_summary(self, chat_id: str | int, summary: str) -> None:
        chat_id = str(chat_id)
        with self._lock:
            chat = self._ensure_chat_locked(chat_id)
            chat["summary"] = summary.strip()[:MAX_SUMMARY_CHARS]
            chat["updated_at"] = _now()
            self._save_locked()

    def reset(self, chat_id: str | int) -> bool:
        chat_id = str(chat_id)
        with self._lock:
            existed = self._data.get("chats", {}).pop(chat_id, None) is not None
            if existed:
                self._save_locked()
            return existed

    def reset_all(self) -> int:
        with self._lock:
            count = len(self._data.get("chats", {}))
            self._data = self._empty_data()
            self._save_locked()
            return count

    def stats(self, chat_id: str | int) -> dict[str, Any]:
        chat_id = str(chat_id)
        with self._lock:
            chat = self._data.get("chats", {}).get(chat_id)
            if not chat:
                return {"exists": False, "turns": 0, "messages": 0, "summary": ""}
            return {
                "exists": True,
                "title": chat.get("title", ""),
                "turns": int(chat.get("turns", 0)),
                "messages": len(chat.get("messages", [])),
                "summary": chat.get("summary", ""),
                "updated_at": chat.get("updated_at", ""),
            }

    def list_chats(self) -> list[dict[str, Any]]:
        with self._lock:
            result = []
            for chat_id, chat in self._data.get("chats", {}).items():
                result.append(
                    {
                        "chat_id": chat_id,
                        "title": chat.get("title", ""),
                        "turns": int(chat.get("turns", 0)),
                        "messages": len(chat.get("messages", [])),
                        "updated_at": chat.get("updated_at", ""),
                        "summary": chat.get("summary", ""),
                    }
                )
            result.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
            return result
