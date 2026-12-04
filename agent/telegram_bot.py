"""Telegram bot interface (python-telegram-bot, long polling)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from typing import Any

from telegram import BotCommand, LinkPreviewOptions, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .agent_core import AgentCore
from .config import Settings, get_settings
from .logging_utils import get_action_log
from .tools import TOOLS

logger = logging.getLogger("agent.telegram")

TELEGRAM_MESSAGE_LIMIT = 4000

HELP_TEXT = """Я локальный AI-агент с инструментами.

Что умею:
• искать в интернете (DuckDuckGo)
• узнавать погоду в любом городе (Open-Meteo)
• смотреть курсы криптовалют (CoinGecko)
• читать и записывать файлы в workspace
• выполнять безопасные терминальные команды
• делать HTTP-запросы к публичным API
• помнить контекст диалога (memory.json) и вести лог действий

Примеры:
— Какая погода в Москве?
— Сколько стоит Bitcoin в рублях?
— Найди последние новости про OpenAI и кратко перескажи.
— Запиши в файл notes.txt список моих задач.
— Покажи файлы в workspace.
— Выполни команду: ls -la

Команды:
/start — приветствие
/help — эта справка
/memory — краткое резюме диалога
/reset — очистить память этого чата
/status — модель и состояние агента
"""


def _user_meta(update: Update) -> dict[str, Any]:
    user = update.effective_user
    chat = update.effective_chat
    if user is None:
        return {"title": f"chat {chat.id if chat else 'unknown'}"}
    name = " ".join(part for part in (user.first_name, user.last_name) if part).strip()
    title = name or (user.username and f"@{user.username}") or f"user {user.id}"
    return {
        "title": title,
        "user_id": user.id,
        "username": user.username or "",
    }


def _is_allowed(update: Update, settings: Settings) -> bool:
    if not settings.allowed_telegram_ids:
        return True
    user = update.effective_user
    return bool(user and user.id in settings.allowed_telegram_ids)


def plain_text_for_telegram(text: str) -> str:
    """Make agent Markdown readable in Telegram plain-text mode.

    We intentionally avoid parse_mode: model-generated HTML/Markdown can break
    Telegram formatting. Instead we strip/convert the most common constructs.
    """
    text = (text or "").replace("\r\n", "\n")
    text = re.sub(r"```[a-zA-Z0-9_+-]*\n?", "", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 (\2)", text)
    text = text.replace("`", "")
    text = re.sub(r"(?m)^(\s*)[-*]\s+", r"\1• ", text)
    return text


def split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split long text into Telegram-friendly chunks without breaking lines."""
    text = text or ""
    if len(text) <= limit:
        return [text] if text else ["(пустой ответ)"]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append("".join(current).rstrip())
                current, current_len = [], 0
            chunks.append(line[:limit].rstrip())
            line = line[limit:]
        if current_len + len(line) > limit:
            chunks.append("".join(current).rstrip())
            current, current_len = [], 0
        current.append(line)
        current_len += len(line)
    if current:
        chunks.append("".join(current).rstrip())
    return [chunk for chunk in chunks if chunk] or ["(пустой ответ)"]


async def _typing_loop(bot: Any, chat_id: int) -> None:
    """Keep the 'typing…' indicator alive while the agent works."""
    while True:
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception:  # noqa: BLE001 - typing is best-effort
            pass
        await asyncio.sleep(4.5)


async def _send_long(update: Update, text: str) -> None:
    message = update.effective_message
    if message is None:
        return
    for chunk in split_message(plain_text_for_telegram(text)):
        await message.reply_text(
            chunk,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
        )


async def _guard(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    settings: Settings = context.application.bot_data["settings"]
    if _is_allowed(update, settings):
        return True
    user = update.effective_user
    get_action_log(settings).event(
        "unauthorized_access",
        user_id=user.id if user else None,
        username=user.username if user else None,
    )
    if update.effective_message:
        await update.effective_message.reply_text("⛔ Доступ к этому боту ограничен.")
    return False


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    await _send_long(update, "Привет! Я локальный AI-агент с инструментами.\n\n" + HELP_TEXT)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    await _send_long(update, HELP_TEXT)


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    agent: AgentCore = context.application.bot_data["agent"]
    chat_id = update.effective_chat.id
    existed = await asyncio.to_thread(agent.reset, chat_id)
    text = "🧹 Память этого чата очищена." if existed else "Память этого чата уже пуста."
    await _send_long(update, text)


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    agent: AgentCore = context.application.bot_data["agent"]
    chat_id = update.effective_chat.id
    stats = await asyncio.to_thread(agent.stats, chat_id)
    if not stats.get("exists"):
        await _send_long(update, "Память этого чата пока пуста.")
        return
    summary = (stats.get("summary") or "").strip() or "(резюме пока нет)"
    text = (
        f"🧠 Память чата\n"
        f"Обращений: {stats.get('turns', 0)}\n"
        f"Сообщений сохранено: {stats.get('messages', 0)}\n"
        f"Обновлено: {stats.get('updated_at', '—')}\n\n"
        f"Краткое резюме:\n{summary}"
    )
    await _send_long(update, text)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    settings: Settings = context.application.bot_data["settings"]
    agent: AgentCore = context.application.bot_data["agent"]
    stats = await asyncio.to_thread(agent.stats, update.effective_chat.id)
    text = (
        "⚙️ Статус агента\n"
        f"Модель: {settings.openai_model}\n"
        f"Инструментов: {len(TOOLS)}\n"
        f"Память: {'есть' if stats.get('exists') else 'пуста'} "
        f"({stats.get('turns', 0)} обращений)\n"
        f"Лог действий: {settings.actions_file}\n"
        f"Workspace: {settings.workspace_dir}"
    )
    await _send_long(update, text)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    message = update.effective_message
    if message is None or not message.text:
        return
    user_text = message.text.strip()
    if not user_text:
        return
    if len(user_text) > 8000:
        await _send_long(update, "Сообщение слишком длинное. Максимум — 8000 символов.")
        return

    agent: AgentCore = context.application.bot_data["agent"]
    chat_id = update.effective_chat.id
    locks: dict[int, asyncio.Lock] = context.application.bot_data.setdefault("chat_locks", {})
    lock = locks.setdefault(chat_id, asyncio.Lock())

    async with lock:
        typing_task = asyncio.create_task(_typing_loop(context.bot, chat_id))
        try:
            reply = await asyncio.to_thread(
                agent.run,
                chat_id,
                user_text,
                _user_meta(update),
            )
        except Exception as exc:  # noqa: BLE001 - never crash the bot because of one message
            logger.exception("Ошибка обработки сообщения")
            get_action_log(context.application.bot_data["settings"]).event(
                "telegram_handler_error", chat_id=chat_id, error=str(exc)
            )
            reply = None
        finally:
            typing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing_task

    if reply is None:
        await _send_long(
            update,
            "Произошла непредвиденная ошибка. Детали записаны в logs/agent.log.",
        )
        return
    await _send_long(update, reply.text)


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _guard(update, context):
        return
    await _send_long(update, "Неизвестная команда. Используйте /help.")


async def _post_init(application: Application) -> None:
    await application.bot.set_my_commands(
        [
            BotCommand("start", "Запустить агента"),
            BotCommand("help", "Справка и примеры"),
            BotCommand("memory", "Резюме диалога"),
            BotCommand("reset", "Очистить память чата"),
            BotCommand("status", "Состояние агента"),
        ]
    )
    me = await application.bot.get_me()
    logger.info("Бот подключён: @%s (id=%s)", me.username, me.id)


def build_application(settings: Settings, agent: AgentCore) -> Application:
    application = (
        Application.builder()
        .token(settings.bot_token)
        .concurrent_updates(8)
        .post_init(_post_init)
        .build()
    )
    application.bot_data["settings"] = settings
    application.bot_data["agent"] = agent
    application.bot_data["chat_locks"] = {}

    private = filters.ChatType.PRIVATE
    application.add_handler(CommandHandler("start", cmd_start, filters=private))
    application.add_handler(CommandHandler("help", cmd_help, filters=private))
    application.add_handler(CommandHandler("reset", cmd_reset, filters=private))
    application.add_handler(CommandHandler("memory", cmd_memory, filters=private))
    application.add_handler(CommandHandler("status", cmd_status, filters=private))
    application.add_handler(
        MessageHandler(filters.ChatType.PRIVATE & filters.TEXT & ~filters.COMMAND, handle_message)
    )
    application.add_handler(
        MessageHandler(filters.ChatType.PRIVATE & filters.COMMAND, unknown_command)
    )
    return application


def run_bot(
    settings: Settings | None = None,
    agent: AgentCore | None = None,
) -> None:
    cfg = settings or get_settings()
    if cfg.config_errors:
        raise RuntimeError("; ".join(cfg.config_errors))
    if not cfg.allowed_telegram_ids:
        logger.warning(
            "ALLOWED_TELEGRAM_IDS не задан: бот доступен любому пользователю Telegram. "
            "Для личного бота рекомендуется указать свой Telegram ID."
        )
    get_action_log(cfg).event("bot_start", model=cfg.openai_model)
    application = build_application(cfg, agent or AgentCore(cfg))
    logger.info("Запуск Telegram-бота (long polling). Ctrl+C для остановки.")
    application.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )
