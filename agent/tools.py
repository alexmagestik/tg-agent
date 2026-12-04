"""LangChain tools available to the agent.

Safety model:
* File tools are sandboxed to WORKSPACE_DIR.
* Terminal commands use a strict whitelist, no shell, and a sandbox cwd.
* HTTP requests block private/loopback/link-local targets (configurable).
"""

from __future__ import annotations

import ipaddress
import json
import os
import shlex
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from langchain_core.tools import tool

from .config import Settings, get_settings

MAX_TOOL_TEXT = 20_000
MAX_FILE_WRITE_BYTES = 1_000_000

WEATHER_CODES = {
    0: "Ясно",
    1: "Преимущественно ясно",
    2: "Переменная облачность",
    3: "Пасмурно",
    45: "Туман",
    48: "Изморозь и туман",
    51: "Слабая морось",
    53: "Умеренная морось",
    55: "Сильная морось",
    56: "Слабая ледяная морось",
    57: "Сильная ледяная морось",
    61: "Слабый дождь",
    63: "Умеренный дождь",
    65: "Сильный дождь",
    66: "Слабый ледяной дождь",
    67: "Сильный ледяной дождь",
    71: "Слабый снегопад",
    73: "Умеренный снегопад",
    75: "Сильный снегопад",
    77: "Снежные зёрна",
    80: "Слабый ливень",
    81: "Умеренный ливень",
    82: "Сильный ливень",
    85: "Слабый снежный ливень",
    86: "Сильный снежный ливень",
    95: "Гроза",
    96: "Гроза с небольшим градом",
    99: "Гроза с сильным градом",
}

COIN_ALIASES = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "биткоин": "bitcoin",
    "биткойн": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "эфириум": "ethereum",
    "эфир": "ethereum",
    "ton": "the-open-network",
    "toncoin": "the-open-network",
    "the-open-network": "the-open-network",
    "usdt": "tether",
    "tether": "tether",
    "usdc": "usd-coin",
    "usd-coin": "usd-coin",
    "bnb": "binancecoin",
    "binancecoin": "binancecoin",
    "sol": "solana",
    "solana": "solana",
    "xrp": "ripple",
    "ripple": "ripple",
    "doge": "dogecoin",
    "dogecoin": "dogecoin",
    "ada": "cardano",
    "cardano": "cardano",
    "dot": "polkadot",
    "polkadot": "polkadot",
    "ltc": "litecoin",
    "litecoin": "litecoin",
    "trx": "tron",
    "tron": "tron",
    "shib": "shiba-inu",
    "shiba-inu": "shiba-inu",
    "matic": "matic-network",
    "polygon": "matic-network",
}

CURRENCY_ALIASES = {
    "usd": "usd",
    "доллар": "usd",
    "доллары": "usd",
    "dollar": "usd",
    "eur": "eur",
    "евро": "eur",
    "euro": "eur",
    "rub": "rub",
    "руб": "rub",
    "рубль": "rub",
    "рубли": "rub",
    "ruble": "rub",
    "gbp": "gbp",
    "фунт": "gbp",
    "jpy": "jpy",
    "иена": "jpy",
    "cny": "cny",
    "юань": "cny",
    "uah": "uah",
    "гривна": "uah",
    "kzt": "kzt",
    "тенге": "kzt",
    "chf": "chf",
    "aud": "aud",
    "cad": "cad",
    "inr": "inr",
    "try": "try",
}

WIND_DIRECTIONS = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]


class ToolError(Exception):
    """Expected, user-readable tool failure."""


def _clip(text: str, limit: int = MAX_TOOL_TEXT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... <ответ обрезан, всего {len(text)} символов>"


def _relative_to_workspace(path: Path, workspace: Path) -> str:
    try:
        return str(path.relative_to(workspace))
    except ValueError:
        return str(path)


def _workspace() -> Path:
    workspace = get_settings().workspace_dir.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _safe_path(raw_path: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ToolError("Путь не указан.")
    if "\x00" in raw_path:
        raise ToolError("Недопустимый путь.")
    workspace = _workspace()
    candidate = Path(raw_path.strip())
    if not candidate.is_absolute():
        candidate = workspace / candidate
    resolved = candidate.resolve(strict=False)
    if resolved != workspace and workspace not in resolved.parents:
        raise ToolError(
            f"Доступ разрешён только внутри sandbox-каталога: {workspace}"
        )
    return resolved


# --------------------------------------------------------------------------- web search
@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web with DuckDuckGo and return titles, URLs and snippets.

    Use this for current events, news, facts you are not sure about, documentation,
    or any information that may have changed recently.

    Args:
        query: Search query in any language.
        max_results: How many results to return (1-10).
    """
    query = (query or "").strip()
    if not query:
        return "Ошибка: пустой поисковый запрос."
    try:
        max_results = max(1, min(int(max_results), 10))
    except (TypeError, ValueError):
        max_results = 5

    try:
        try:
            from ddgs import DDGS  # modern package name
        except ImportError:  # pragma: no cover - compatibility fallback
            from duckduckgo_search import DDGS  # type: ignore

        results = []
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                results = DDGS().text(query, max_results=max_results)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if "no results found" in str(exc).lower():
                    break
                if attempt == 0:
                    time.sleep(1.5)
        if not results and last_error is not None:
            if "no results found" in str(last_error).lower():
                return (
                    f"По запросу «{query}» ничего не найдено. "
                    "Попробуйте переформулировать запрос."
                )
            raise last_error
    except Exception as exc:  # noqa: BLE001
        return (
            f"Ошибка поиска DuckDuckGo: {exc}. "
            "Не повторяйте этот запрос много раз — DuckDuckGo мог ограничить частоту. "
            "Подождите минуту или используйте другой источник."
        )

    if not results:
        return f"По запросу «{query}» ничего не найдено. Попробуйте переформулировать запрос."

    lines = [f"Результаты поиска DuckDuckGo по запросу: {query}"]
    for index, item in enumerate(results, start=1):
        title = str(item.get("title") or "Без заголовка").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        body = " ".join(str(item.get("body") or "").split())
        if len(body) > 700:
            body = body[:700] + "…"
        lines.append(f"\n{index}. {title}\n   URL: {url}\n   {body}")
    lines.append("\nИсточник: DuckDuckGo.")
    return _clip("\n".join(lines))


# --------------------------------------------------------------------------- HTTP
def _validate_public_url(url: str, settings: Settings) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ToolError("Разрешены только HTTP/HTTPS URL.")
    if not parsed.hostname:
        raise ToolError("В URL отсутствует имя хоста.")
    host = parsed.hostname.strip().lower()
    if settings.allow_private_http:
        return
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ToolError("Запросы к localhost и локальным доменам запрещены.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError(f"Не удалось разрешить хост {host}: {exc}") from exc
    for info in infos:
        address = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ToolError(
                "Запросы к приватным, локальным и служебным IP-адресам запрещены "
                "(ALLOW_PRIVATE_HTTP=false)."
            )


@tool
def http_request(
    url: str,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | list[Any] | str | None = None,
    timeout: int = 20,
) -> str:
    """Make an HTTP API request with the requests library.

    Use this for public APIs and web endpoints. Supports GET, POST, PUT, PATCH,
    DELETE and HEAD. The response body is truncated to 20,000 characters.

    Args:
        url: Full http(s) URL.
        method: HTTP method, default GET.
        params: Optional query parameters.
        headers: Optional HTTP headers (e.g. Accept, User-Agent).
        json_body: Optional JSON body for POST/PUT/PATCH (object or JSON string).
        timeout: Request timeout in seconds (3-60).
    """
    settings = get_settings()
    method = (method or "GET").strip().upper()
    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"}:
        return f"Ошибка: метод {method!r} не поддерживается."
    if not url or not isinstance(url, str):
        return "Ошибка: URL не указан."
    try:
        timeout = max(3, min(int(timeout), 60))
    except (TypeError, ValueError):
        timeout = settings.http_timeout

    body = json_body
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return "Ошибка: json_body передан строкой, но это не валидный JSON."

    current_url = url.strip()
    current_method = method
    current_body = body
    response: requests.Response | None = None
    sessions = requests.Session()
    try:
        for _hop in range(5):
            _validate_public_url(current_url, settings)
            response = sessions.request(
                current_method,
                current_url,
                params=params if _hop == 0 else None,
                headers=headers,
                json=current_body,
                timeout=timeout,
                allow_redirects=False,
            )
            location = response.headers.get("Location")
            if response.status_code in {301, 302, 303, 307, 308} and location:
                current_url = urljoin(current_url, location)
                if response.status_code in {301, 302, 303} and current_method not in {"GET", "HEAD"}:
                    current_method = "GET"
                    current_body = None
                params = None
                continue
            break
        else:
            return "Ошибка: слишком много редиректов (больше 5)."
    except ToolError as exc:
        return f"Ошибка: {exc}"
    except requests.RequestException as exc:
        return f"Ошибка HTTP-запроса: {exc}"
    finally:
        sessions.close()

    if response is None:  # pragma: no cover - defensive
        return "Ошибка: пустой ответ."

    content_type = response.headers.get("Content-Type", "")
    if "json" in content_type.lower():
        try:
            body_text = json.dumps(response.json(), ensure_ascii=False, indent=2)
        except ValueError:
            body_text = response.text
    else:
        body_text = response.text

    if response.status_code == 204 or not body_text:
        body_text = "(пустой ответ)"

    result = (
        f"HTTP {response.status_code} {response.reason}\n"
        f"URL: {response.url}\n"
        f"Content-Type: {content_type or 'не указан'}\n"
        f"---\n{body_text}"
    )
    return _clip(result)


# --------------------------------------------------------------------------- files
@tool
def read_file(path: str, max_chars: int = 50_000) -> str:
    """Read a UTF-8 text file from the agent workspace.

    Args:
        path: File path relative to the workspace (absolute paths inside it are allowed).
        max_chars: Maximum number of characters to return (1000-200000).
    """
    try:
        target = _safe_path(path)
    except ToolError as exc:
        return f"Ошибка: {exc}"
    if not target.exists():
        return f"Ошибка: файл не найден: {_relative_to_workspace(target, _workspace())}"
    if target.is_dir():
        return f"Ошибка: {path!r} — это каталог, используйте list_files."
    try:
        max_chars = max(1000, min(int(max_chars), 200_000))
    except (TypeError, ValueError):
        max_chars = 50_000
    try:
        size = target.stat().st_size
        with target.open("rb") as fh:
            # Read at most enough bytes for max_chars UTF-8 characters.
            raw = fh.read(max_chars * 4 + 4)
    except OSError as exc:
        return f"Ошибка чтения файла: {exc}"
    if b"\x00" in raw[:8192]:
        return "Ошибка: файл похож на бинарный, чтение как текста невозможно."
    text = raw.decode("utf-8", errors="replace")
    truncated = len(text) > max_chars or size > len(raw)
    if len(text) > max_chars:
        text = text[:max_chars]
    if truncated:
        text += f"\n... <файл обрезан: показано {len(text)} символов из {size} байт>"
    return text


@tool
def write_file(path: str, content: str, append: bool = False) -> str:
    """Write or append a UTF-8 text file inside the agent workspace.

    Parent directories are created automatically. Use append=true to add to an
    existing file instead of overwriting it.

    Args:
        path: File path relative to the workspace.
        content: Text content to write.
        append: Append to the file instead of overwriting it.
    """
    try:
        target = _safe_path(path)
    except ToolError as exc:
        return f"Ошибка: {exc}"
    if not isinstance(content, str):
        content = str(content)
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_FILE_WRITE_BYTES:
        return f"Ошибка: слишком большой объём ({len(encoded)} байт, максимум {MAX_FILE_WRITE_BYTES})."
    if target.exists() and target.is_dir():
        return f"Ошибка: {path!r} — это каталог."
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
    except OSError as exc:
        return f"Ошибка записи файла: {exc}"
    action = "добавлено в" if append else "записано в"
    return (
        f"Успешно {action} {_relative_to_workspace(target, _workspace())}: "
        f"{len(encoded)} байт, {len(content)} символов."
    )


@tool
def list_files(directory: str = ".", recursive: bool = False, max_items: int = 100) -> str:
    """List files and directories inside the agent workspace.

    Args:
        directory: Directory relative to the workspace (default ".").
        recursive: List nested files too.
        max_items: Maximum number of entries (1-500).
    """
    try:
        root = _safe_path(directory or ".")
    except ToolError as exc:
        return f"Ошибка: {exc}"
    if not root.exists():
        return f"Ошибка: каталог не найден: {directory}"
    if not root.is_dir():
        return f"Ошибка: {directory!r} — это файл, используйте read_file."
    try:
        max_items = max(1, min(int(max_items), 500))
    except (TypeError, ValueError):
        max_items = 100
    workspace = _workspace()
    try:
        iterator = root.rglob("*") if recursive else root.iterdir()
        entries = sorted(iterator, key=lambda item: (not item.is_dir(), str(item).lower()))
    except OSError as exc:
        return f"Ошибка чтения каталога: {exc}"

    lines = [f"Содержимое {_relative_to_workspace(root, workspace)}:"]
    shown = 0
    for entry in entries:
        try:
            resolved = entry.resolve()
        except OSError:
            continue
        if resolved != workspace and workspace not in resolved.parents:
            continue
        rel = _relative_to_workspace(entry, workspace)
        if entry.is_dir():
            lines.append(f"  [dir]  {rel}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            lines.append(f"  [file] {rel} ({size} байт)")
        shown += 1
        if shown >= max_items:
            lines.append(f"  ... показаны первые {max_items} записей")
            break
    if shown == 0:
        lines.append("  (пусто)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- terminal
ALLOWED_COMMANDS = {
    "pwd",
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "find",
    "echo",
    "date",
    "whoami",
    "uname",
    "df",
    "du",
    "stat",
    "file",
    "sort",
    "uniq",
    "cut",
    "tr",
}

BLOCKED_FLAGS = {
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-delete",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-fls",
    "-L",
    "-H",
    "--compress-program",
    "--files0-from",
    "--random-source",
    "--dereference",
    "--dereference-command-line",
    "--dereference-recursive",
}
FORBIDDEN_CHARS = set(";&|><$`\n\r\x00")


def _validate_command(command: str, settings: Settings) -> tuple[list[str], Path]:
    command = (command or "").strip()
    if not command:
        raise ToolError("Команда не указана.")
    if len(command) > 2000:
        raise ToolError("Команда слишком длинная (максимум 2000 символов).")
    if any(char in FORBIDDEN_CHARS for char in command):
        raise ToolError(
            "Команда содержит запрещённые символы оболочки (; | & > < $ ` и переводы строк)."
        )
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise ToolError(f"Не удалось разобрать команду: {exc}") from exc
    if not tokens:
        raise ToolError("Команда не указана.")

    executable = tokens[0]
    if "/" in executable or "\\" in executable:
        raise ToolError("Указывайте имя команды без пути, например: ls -la")
    if executable not in ALLOWED_COMMANDS:
        allowed = ", ".join(sorted(ALLOWED_COMMANDS))
        raise ToolError(f"Команда {executable!r} не входит в безопасный список. Разрешено: {allowed}.")

    workspace = _workspace()
    for token in tokens[1:]:
        lowered = token.lower()
        # Short flags are case-sensitive: -L (follow symlinks) must not block -l (long listing).
        flag_name = token.split("=", 1)[0]
        if flag_name in BLOCKED_FLAGS or any(part in lowered for part in ("-exec", "-delete", "-fprint", "-fls")):
            raise ToolError(f"Флаг {token!r} запрещён по соображениям безопасности.")
        if token.startswith("/") or token.startswith("~"):
            raise ToolError(f"Абсолютные пути вне sandbox запрещены: {token!r}")

        # Catch paths glued to short options, e.g. "sort -o../outside.txt".
        if token.startswith("-"):
            if "/" in token or "\\" in token:
                raise ToolError(f"Путь в опции запрещён: {token!r}")
            if ".." in token:
                raise ToolError(f"Переход по '..' в опции запрещён: {token!r}")
        elif ".." in Path(token).parts:
            raise ToolError(f"Переход по '..' запрещён: {token!r}")

        if token.startswith("-") and "=" in token:
            value = token.split("=", 1)[1]
            if value.startswith(("/", "~")) or ".." in Path(value).parts:
                raise ToolError(f"Путь в опции выходит за пределы sandbox: {token!r}")
        # Reject access through a symlink pointing outside the workspace.
        candidate = workspace / token
        try:
            if candidate.exists():
                resolved = candidate.resolve()
                if resolved != workspace and workspace not in resolved.parents:
                    raise ToolError(f"Путь через symlink выходит за пределы sandbox: {token!r}")
        except OSError:
            continue

    if executable == "date":
        for token in tokens[1:]:
            if not token.startswith("+") and token not in {"-u", "-R", "-I", "-Idate", "-Iseconds"}:
                raise ToolError("Для date разрешены только вывод даты и флаги -u/-R/-I.")
    if executable == "find":
        for token in tokens[1:]:
            if token in {"-L", "-H", "-P"} or token.startswith("-L"):
                raise ToolError("Флаги следования по symlink для find запрещены.")
    if executable == "grep":
        for token in tokens[1:]:
            if token.startswith("-") and not token.startswith("--") and "R" in token:
                raise ToolError("grep -R (следование по symlink) запрещён, используйте grep -r.")

    return tokens, workspace


@tool
def run_terminal(command: str) -> str:
    """Run a safe, whitelisted terminal command in the agent workspace.

    This is NOT a full shell: pipes, redirects, command substitution and shell
    operators are blocked. Only basic read-only commands are allowed:
    pwd, ls, cat, head, tail, wc, grep, find, echo, date, whoami, uname,
    df, du, stat, file, sort, uniq, cut, tr.

    Args:
        command: Command line, e.g. "ls -la" or "grep -n TODO notes.txt".
    """
    settings = get_settings()
    try:
        tokens, workspace = _validate_command(command, settings)
    except ToolError as exc:
        return f"Ошибка безопасности: {exc}"

    safe_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"OPENAI_API_KEY", "BOT_TOKEN", "TELEGRAM_BOT_TOKEN"}
    }
    safe_env["HOME"] = str(workspace)
    try:
        completed = subprocess.run(
            tokens,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=settings.terminal_timeout,
            check=False,
            env=safe_env,
        )
    except subprocess.TimeoutExpired:
        return f"Ошибка: команда превысила лимит {settings.terminal_timeout} секунд и была остановлена."
    except FileNotFoundError:
        return f"Ошибка: команда {tokens[0]!r} не найдена в системе."
    except OSError as exc:
        return f"Ошибка запуска команды: {exc}"

    output = completed.stdout or ""
    if completed.stderr:
        output += ("\n" if output else "") + "STDERR:\n" + completed.stderr
    if not output.strip():
        output = "(нет вывода)"
    result = (
        f"Команда: {' '.join(tokens)}\n"
        f"Код возврата: {completed.returncode}\n"
        f"Рабочий каталог: {workspace}\n"
        f"---\n{output}"
    )
    return _clip(result)


# --------------------------------------------------------------------------- weather
def _wind_direction(degrees: Any) -> str:
    try:
        value = float(degrees) % 360
    except (TypeError, ValueError):
        return "—"
    return WIND_DIRECTIONS[int((value + 22.5) // 45) % 8]


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city via the free Open-Meteo API.

    The city name is geocoded first, then current temperature, wind and conditions
    are returned. Use this for any weather question.

    Args:
        city: City name, e.g. "Москва", "Saint Petersburg", "Tokyo".
    """
    city = (city or "").strip()
    if not city:
        return "Уточните, пожалуйста, для какого города нужна погода."
    settings = get_settings()
    try:
        geo_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 5, "language": "ru", "format": "json"},
            timeout=settings.http_timeout,
        )
        geo_response.raise_for_status()
        geo_data = geo_response.json()
    except requests.RequestException as exc:
        return f"Не удалось определить координаты города «{city}»: {exc}"
    except ValueError:
        return "Геокодинг вернул некорректный ответ."

    places = geo_data.get("results") or []
    if not places:
        return f"Город «{city}» не найден. Уточните название (например, «Москва» или «Moscow»)."
    place = places[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if latitude is None or longitude is None:
        return "Геокодинг не вернул координаты города."

    try:
        forecast_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current_weather": "true",
                "timezone": "auto",
            },
            timeout=settings.http_timeout,
        )
        forecast_response.raise_for_status()
        forecast = forecast_response.json()
    except requests.RequestException as exc:
        return f"Не удалось получить погоду: {exc}"
    except ValueError:
        return "Сервис погоды вернул некорректный ответ."

    current = forecast.get("current_weather")
    if not current:
        return "Сервис погоды не вернул текущие данные. Попробуйте позже."
    units = forecast.get("current_weather_units") or {}

    name = place.get("name", city)
    country = place.get("country", "")
    region = place.get("admin1", "")
    location_parts = [name]
    if region and region != name:
        location_parts.append(region)
    if country:
        location_parts.append(country)
    location = ", ".join(str(part) for part in location_parts)

    code = current.get("weathercode")
    try:
        code_int = int(code)
    except (TypeError, ValueError):
        code_int = -1
    condition = WEATHER_CODES.get(code_int, f"Код WMO {code}")

    temp_unit = str(units.get("temperature", "°C"))
    wind_unit = str(units.get("windspeed", "км/ч")).replace("km/h", "км/ч")
    temperature = current.get("temperature", "—")
    wind_speed = current.get("windspeed", "—")
    wind_dir = _wind_direction(current.get("winddirection"))
    observation_time = current.get("time", "—")
    timezone_name = forecast.get("timezone", "")

    lines = [
        f"Погода: {location}",
        f"Температура: {temperature} {temp_unit}",
        f"Ветер: {wind_speed} {wind_unit}, направление {wind_dir}",
        f"Условия: {condition}",
        f"Наблюдение: {observation_time}" + (f" ({timezone_name})" if timezone_name else ""),
        "Источник: Open-Meteo (open-meteo.com)",
    ]
    if len(places) > 1:
        alternatives = []
        for item in places[1:4]:
            alt = ", ".join(
                str(part)
                for part in (item.get("name"), item.get("admin1"), item.get("country"))
                if part
            )
            if alt:
                alternatives.append(alt)
        if alternatives:
            lines.append("Другие совпадения: " + "; ".join(alternatives) + ". Уточните город, если нужен другой.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- crypto
def _normalize_coin(coin: str) -> str:
    key = (coin or "").strip().lower()
    if not key:
        raise ToolError("Не указана монета.")
    return COIN_ALIASES.get(key, key.replace(" ", "-"))


def _normalize_currency(currency: str) -> str:
    key = (currency or "usd").strip().lower()
    return CURRENCY_ALIASES.get(key, key)


def get_crypto_price(coin: str, currency: str = "usd") -> float:
    """Return the current cryptocurrency price as a float via CoinGecko.

    This is the plain Python API used by tests and other code; the LangChain tool
    that the agent calls is ``crypto_price`` below.
    """
    coin_id = _normalize_coin(coin)
    currency_id = _normalize_currency(currency)
    settings = get_settings()
    try:
        response = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": coin_id, "vs_currencies": currency_id},
            timeout=settings.http_timeout,
        )
        if response.status_code == 429:
            raise ToolError("CoinGecko ограничил частоту запросов. Попробуйте через минуту.")
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise ToolError(f"Ошибка запроса к CoinGecko: {exc}") from exc
    except ValueError as exc:
        raise ToolError("CoinGecko вернул некорректный ответ.") from exc

    if coin_id not in data:
        raise ToolError(
            f"Монета {coin!r} не найдена. Используйте id CoinGecko, например bitcoin, ethereum, solana."
        )
    prices = data.get(coin_id) or {}
    if currency_id not in prices:
        raise ToolError(
            f"Валюта {currency!r} не поддерживается для {coin_id}. Попробуйте usd, eur, rub."
        )
    try:
        return float(prices[currency_id])
    except (TypeError, ValueError) as exc:
        raise ToolError("CoinGecko вернул цену в неизвестном формате.") from exc


def _format_price(value: float) -> str:
    if value >= 1:
        formatted = f"{value:,.2f}".replace(",", " ")
    elif value >= 0.0001:
        formatted = f"{value:.6f}".rstrip("0").rstrip(".")
    else:
        formatted = f"{value:.10f}".rstrip("0").rstrip(".")
    return formatted


@tool
def crypto_price(coin: str, currency: str = "usd") -> str:
    """Get the current cryptocurrency price from CoinGecko (no API key required).

    Args:
        coin: Coin name or ticker: bitcoin/btc, ethereum/eth, ton, solana/sol,
            dogecoin/doge, cardano/ada, etc.
        currency: Fiat currency: usd, eur, rub, gbp, etc. Defaults to usd.
    """
    currency_id = _normalize_currency(currency)
    try:
        price = get_crypto_price(coin, currency_id)
    except ToolError as exc:
        return f"Ошибка: {exc}"
    display_name = (coin or "").strip()
    coin_id = _normalize_coin(coin)
    if display_name.lower() != coin_id:
        display_name = f"{display_name} ({coin_id})"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"Курс {display_name}: {_format_price(price)} {currency_id.upper()}\n"
        f"Данные: CoinGecko, {timestamp}\n"
        "Источник: coingecko.com"
    )


TOOLS = [
    web_search,
    http_request,
    read_file,
    write_file,
    list_files,
    run_terminal,
    get_weather,
    crypto_price,
]
