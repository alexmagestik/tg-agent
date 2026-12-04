"""Offline tests for safety boundaries, memory and Telegram formatting.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.config import get_settings
from agent.memory import MemoryStore
from agent.telegram_bot import plain_text_for_telegram, split_message
from agent.tools import (
    http_request,
    read_file,
    run_terminal,
    write_file,
)


class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workspace = get_settings().workspace_dir.resolve()

    def test_file_write_and_read_roundtrip(self) -> None:
        name = "__unittest_note__.txt"
        path = self.workspace / name
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        self.assertIn("Успешно", write_file.invoke({"path": name, "content": "hello"}))
        self.assertEqual(read_file.invoke({"path": name}), "hello")

    def test_file_tools_reject_traversal(self) -> None:
        result = write_file.invoke({"path": "../escape.txt", "content": "x"})
        self.assertIn("sandbox", result)
        result = read_file.invoke({"path": "../.env"})
        self.assertIn("sandbox", result)

    def test_terminal_blocks_shell_and_traversal(self) -> None:
        commands = [
            "cat ../.env",
            "ls; rm -rf /",
            "find . -exec cat {} +",
            "sort -o../outside.txt README.md",
            "grep -R hello .",
            "du -L .",
            "cat /etc/passwd",
            "date 010100002000",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertIn("Ошибка безопасности", run_terminal.invoke({"command": command}))

    def test_terminal_allows_safe_command(self) -> None:
        result = run_terminal.invoke({"command": "pwd"})
        self.assertIn("Код возврата: 0", result)
        self.assertIn(str(self.workspace), result)

    def test_http_blocks_private_addresses(self) -> None:
        result = http_request.invoke({"url": "http://127.0.0.1:9", "timeout": 3})
        self.assertIn("приватным", result)


class MemoryTests(unittest.TestCase):
    def test_memory_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            memory = MemoryStore(path=path, max_messages_per_chat=10)
            memory.add_turn("42", "привет", "здравствуйте", summary="Резюме")
            self.assertEqual(memory.get_summary("42"), "Резюме")
            messages = memory.get_recent_messages("42")
            self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
            self.assertEqual(memory.stats("42")["turns"], 1)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("42", data["chats"])
            self.assertTrue(memory.reset("42"))
            self.assertFalse(memory.stats("42")["exists"])

    def test_memory_trims_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            memory = MemoryStore(path=path, max_messages_per_chat=4)
            for index in range(5):
                memory.add_turn("1", f"u{index}", f"a{index}")
            messages = memory.get_recent_messages("1")
            self.assertEqual(len(messages), 4)
            self.assertEqual(messages[0]["content"], "u3")


class TelegramFormattingTests(unittest.TestCase):
    def test_split_message(self) -> None:
        chunks = split_message("a" * 9000)
        self.assertEqual([len(chunk) for chunk in chunks], [4000, 4000, 1000])

    def test_plain_text_markdown(self) -> None:
        result = plain_text_for_telegram(
            "## Итог\n**Bitcoin** стоит `50000` USD.\n- пункт\n"
            "[docs](https://example.com)"
        )
        self.assertIn("Итог", result)
        self.assertIn("Bitcoin стоит 50000 USD", result)
        self.assertIn("• пункт", result)
        self.assertIn("docs (https://example.com)", result)
        self.assertNotIn("**", result)
        self.assertNotIn("`", result)


if __name__ == "__main__":
    unittest.main()
