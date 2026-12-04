#!/usr/bin/env python3
"""Entry point for the local AI agent.

Examples:
    python main.py                  # start Telegram bot
    python main.py bot              # start Telegram bot
    python main.py ask "Какая погода в Москве?"
    python main.py chat             # interactive terminal chat
    python main.py check            # diagnose config, APIs and tools
    python main.py memory --all     # inspect saved memory
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from typing import Any, Callable

import requests

from agent.agent_core import AgentCore
from agent.config import Settings, get_settings
from agent.logging_utils import get_action_log, setup_logging
from agent.memory import MemoryStore
from agent.tools import (
    get_weather,
    crypto_price,
    http_request,
    list_files,
    read_file,
    run_terminal,
    web_search,
    write_file,
)

CLI_BANNER = """Локальный AI-агент (LangChain + OpenAI)
Введите задачу или /help. Выход: /exit.
"""

CLI_HELP = """Команды:
  /help     — эта справка
  /memory   — показать резюме диалога
  /reset    — очистить память CLI-сессии
  /exit     — выйти

Примеры:
  Какая погода в Москве?
  Сколько стоит Bitcoin в рублях?
  Найди в интернете последние новости про OpenAI.
  Запиши в файл notes.txt три идеи для проекта.
  Покажи файлы в workspace.
"""


def _print_header(settings: Settings) -> None:
    print("=" * 64)
    print("  Локальный AI-агент — Telegram / CLI")
    print("=" * 64)
    print(f"  Модель:    {settings.openai_model}")
    print(f"  Workspace: {settings.workspace_dir}")
    print(f"  Память:    {settings.memory_file}")
    print(f"  Лог:       {settings.actions_file}")
    print("=" * 64)


def _require_openai(settings: Settings) -> bool:
    if settings.openai_api_key:
        return True
    print("Ошибка: OPENAI_API_KEY не задан в .env.", file=sys.stderr)
    print("Скопируйте .env.example в .env и заполните ключи.", file=sys.stderr)
    return False


def run_ask(settings: Settings, text: str, chat_id: str, debug: bool) -> int:
    if not _require_openai(settings):
        return 2
    agent = AgentCore(settings)
    reply = agent.run(chat_id, text, {"title": "CLI"})
    print(reply.text)
    if debug:
        print(
            f"\n[debug] tools={reply.tools_used or 'нет'} elapsed={reply.elapsed:.2f}s "
            f"error={reply.error or 'нет'}",
            file=sys.stderr,
        )
    return 0 if not reply.error else 1


def run_chat(settings: Settings, chat_id: str, debug: bool) -> int:
    if not _require_openai(settings):
        return 2
    agent = AgentCore(settings)
    _print_header(settings)
    print(CLI_BANNER)
    while True:
        try:
            raw = input("Вы > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания.")
            break
        if not raw:
            continue
        if raw.lower() in {"/exit", "/quit", "exit", "quit"}:
            print("До свидания.")
            break
        if raw == "/help":
            print(CLI_HELP)
            continue
        if raw == "/reset":
            existed = agent.reset(chat_id)
            print("Память очищена." if existed else "Память уже пуста.")
            continue
        if raw == "/memory":
            stats = agent.stats(chat_id)
            if not stats.get("exists"):
                print("Память пуста.")
            else:
                print(f"Обращений: {stats['turns']}, сообщений: {stats['messages']}")
                print(stats.get("summary") or "(резюме пока нет)")
            continue

        print("Агент > ", end="", flush=True)
        reply = agent.run(chat_id, raw, {"title": "CLI"})
        print(reply.text)
        if debug:
            print(
                f"[debug] tools={reply.tools_used or 'нет'} elapsed={reply.elapsed:.2f}s "
                f"error={reply.error or 'нет'}",
                file=sys.stderr,
            )
    return 0


def run_memory(settings: Settings, chat_id: str | None, reset: bool, show_all: bool) -> int:
    memory = MemoryStore(
        path=settings.memory_file,
        max_messages_per_chat=settings.max_messages_per_chat,
    )
    if reset:
        if show_all:
            count = memory.reset_all()
            print(f"Очищено чатов: {count}.")
        else:
            target = chat_id or "cli"
            print("Память очищена." if memory.reset(target) else "Память уже пуста.")
        return 0

    if show_all or not chat_id:
        chats = memory.list_chats()
        if not chats:
            print("Сохранённой памяти нет.")
            return 0
        print(f"Чатов в памяти: {len(chats)}\n")
        for chat in chats:
            print(
                f"- {chat['chat_id']} | {chat['title']} | обращений: {chat['turns']} | "
                f"обновлено: {chat['updated_at']}"
            )
        if show_all:
            return 0

    target = chat_id or "cli"
    stats = memory.stats(target)
    if not stats.get("exists"):
        print(f"Память для чата {target} пуста.")
        return 0
    print(f"Чат: {target} ({stats.get('title', '')})")
    print(f"Обращений: {stats['turns']}, сообщений: {stats['messages']}")
    print(f"Обновлено: {stats.get('updated_at', '—')}\n")
    print("Резюме:")
    print(stats.get("summary") or "(пусто)")
    print("\nПоследние сообщения:")
    for item in memory.get_recent_messages(target, limit=6):
        role = "Вы" if item["role"] == "user" else "Агент"
        content = item["content"].replace("\n", " ")
        print(f"  {role}: {content[:300]}{'…' if len(content) > 300 else ''}")
    return 0


def run_tools_list() -> int:
    tools = [
        web_search,
        http_request,
        read_file,
        write_file,
        list_files,
        run_terminal,
        get_weather,
        crypto_price,
    ]
    print("Доступные инструменты агента:\n")
    for item in tools:
        first_line = (item.description or "").strip().splitlines()[0]
        print(f"- {item.name}: {first_line}")
    return 0


def _check_result(name: str, fn: Callable[[], Any], *, critical: bool = False) -> bool:
    started = time.monotonic()
    try:
        value = fn()
        elapsed = time.monotonic() - started
        preview = str(value).replace("\n", " ")[:220]
        print(f"  [OK]   {name} ({elapsed:.1f}s): {preview}")
        return True
    except Exception as exc:  # noqa: BLE001 - diagnostics should continue
        elapsed = time.monotonic() - started
        prefix = "[FAIL]" if critical else "[WARN]"
        print(f"  {prefix} {name} ({elapsed:.1f}s): {type(exc).__name__}: {exc}")
        return not critical


def run_check(settings: Settings) -> int:
    print("Проверка конфигурации и инструментов\n")
    print("Конфигурация:")
    print(f"  OPENAI_API_KEY: {'задан' if settings.openai_api_key else 'НЕ ЗАДАН'}")
    print(f"  OPENAI_MODEL:   {settings.openai_model}")
    print(f"  BOT_TOKEN:      {'задан' if settings.bot_token else 'НЕ ЗАДАН'}")
    print(
        "  Доступ:         "
        + (
            "только ID " + ", ".join(str(i) for i in sorted(settings.allowed_telegram_ids))
            if settings.allowed_telegram_ids
            else "любой пользователь (ALLOWED_TELEGRAM_IDS не задан)"
        )
    )

    healthy = True
    if settings.config_errors:
        healthy = False
        print("\nОшибки конфигурации:")
        for error in settings.config_errors:
            print(f"  - {error}")

    print("\nЗависимости:")
    for package in (
        "langchain",
        "langchain-openai",
        "python-telegram-bot",
        "ddgs",
        "requests",
        "python-dotenv",
    ):
        try:
            version = importlib.metadata.version(package)
            print(f"  [OK]   {package} {version}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  [FAIL] {package} не установлен")
            healthy = False

    print("\nИнструменты (реальные запросы):")
    if not _check_result("DuckDuckGo search", lambda: web_search.invoke({"query": "OpenAI", "max_results": 2})):
        print("         Подсказка: DuckDuckGo иногда ограничивает частые запросы.")
    _check_result("Weather (Open-Meteo)", lambda: get_weather.invoke({"city": "Москва"}))
    _check_result(
        "Crypto (CoinGecko)",
        lambda: crypto_price.invoke({"coin": "bitcoin", "currency": "usd"}),
    )
    _check_result(
        "HTTP API",
        lambda: http_request.invoke(
            {
                "url": "https://api.open-meteo.com/v1/forecast",
                "params": {"latitude": 55.75, "longitude": 37.62, "current_weather": "true"},
                "timeout": 15,
            }
        ),
    )

    test_file = settings.workspace_dir / "__check_test__.txt"

    def file_roundtrip() -> str:
        write_file.invoke({"path": test_file.name, "content": "ok"})
        content = read_file.invoke({"path": test_file.name})
        test_file.unlink(missing_ok=True)
        return f"read={content!r}"

    _check_result("File read/write sandbox", file_roundtrip)
    _check_result("Terminal whitelist", lambda: run_terminal.invoke({"command": "ls -la"}))

    print("\nOpenAI API:")
    if settings.openai_api_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                temperature=0,
                timeout=60,
                max_retries=1,
                max_tokens=10,
            )
            started = time.monotonic()
            response = llm.invoke("Ответь одним словом: OK")
            elapsed = time.monotonic() - started
            text = str(response.content).strip().replace("\n", " ")
            print(f"  [OK]   {settings.openai_model} ответил за {elapsed:.1f}s: {text[:100]!r}")
        except Exception as exc:  # noqa: BLE001
            healthy = False
            print(f"  [FAIL] OpenAI API: {type(exc).__name__}: {exc}")
    else:
        healthy = False
        print("  [FAIL] OPENAI_API_KEY не задан")

    print("\nTelegram API:")
    if settings.bot_token:
        try:
            response = requests.get(
                f"https://api.telegram.org/bot{settings.bot_token}/getMe",
                timeout=20,
            )
            data = response.json() if response.content else {}
            if response.ok and data.get("ok"):
                username = (data.get("result") or {}).get("username", "?")
                print(f"  [OK]   Токен валиден, бот @{username}")
            else:
                healthy = False
                description = data.get("description", response.text[:200])
                print(f"  [FAIL] Telegram отклонил токен: {description}")
        except Exception as exc:  # noqa: BLE001
            # Do not print the request URL here: it contains the bot token.
            print(f"  [WARN] Не удалось проверить токен: {type(exc).__name__}")
    else:
        healthy = False
        print("  [FAIL] BOT_TOKEN не задан")

    print("\nИтог:", "всё готово к запуску." if healthy else "есть проблемы, см. выше.")
    return 0 if healthy else 1


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-d", "--debug", action="store_true", help="подробный вывод и DEBUG-логи")

    parser = argparse.ArgumentParser(
        prog="tg-agent",
        description="Локальный AI-агент с инструментами для Telegram и терминала.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("bot", parents=[common], help="запустить Telegram-бота (по умолчанию)")
    ask_parser = subparsers.add_parser("ask", parents=[common], help="выполнить один запрос из терминала")
    ask_parser.add_argument("text", nargs="+", help="текст запроса")
    ask_parser.add_argument("--chat-id", default="cli", help="идентификатор сессии памяти (по умолчанию cli)")
    chat_parser = subparsers.add_parser("chat", parents=[common], help="интерактивный диалог в терминале")
    chat_parser.add_argument("--chat-id", default="cli", help="идентификатор сессии памяти (по умолчанию cli)")
    subparsers.add_parser("check", parents=[common], help="проверить ключи, API и инструменты")
    memory_parser = subparsers.add_parser("memory", parents=[common], help="просмотр/очистка памяти")
    memory_parser.add_argument("--chat-id", help="идентификатор чата (по умолчанию cli)")
    memory_parser.add_argument("--reset", action="store_true", help="очистить память")
    memory_parser.add_argument("--all", action="store_true", help="показать все чаты / очистить всё")
    subparsers.add_parser("tools", parents=[common], help="список инструментов агента")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "bot"

    settings = get_settings()
    setup_logging(settings, debug=args.debug)

    try:
        if command == "bot":
            from agent.telegram_bot import run_bot

            run_bot(settings)
            return 0
        if command == "ask":
            text = " ".join(args.text).strip()
            if not text:
                print("Ошибка: пустой запрос.", file=sys.stderr)
                return 2
            return run_ask(settings, text, args.chat_id, args.debug)
        if command == "chat":
            return run_chat(settings, args.chat_id, args.debug)
        if command == "check":
            return run_check(settings)
        if command == "memory":
            return run_memory(settings, args.chat_id, args.reset, args.all)
        if command == "tools":
            return run_tools_list()
        parser.print_help()
        return 2
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        return 130
    except RuntimeError as exc:
        print(f"Ошибка запуска: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Критическая ошибка: {type(exc).__name__}: {exc}", file=sys.stderr)
        get_action_log(settings).event("fatal_error", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
