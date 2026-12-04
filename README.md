# Локальный AI-агент для Telegram и терминала

Агент на Python 3.10+, OpenAI API и LangChain. Понимает задачи на естественном
языке, сам выбирает инструменты, выполняет действия и помнит контекст диалога.

Работает в двух режимах:

- **Telegram-бот** — long polling, команды, память по каждому чату;
- **CLI** — одиночный запрос или интерактивный диалог прямо в терминале.

## Возможности

| Инструмент | Что делает |
|---|---|
| `web_search` | Поиск в интернете через DuckDuckGo |
| `http_request` | HTTP-запросы к публичным API через `requests` |
| `read_file` / `write_file` / `list_files` | Чтение, запись и список файлов в sandbox `workspace/` |
| `run_terminal` | Безопасные терминальные команды по белому списку |
| `get_weather` | Погода по названию города: geocoding + Open-Meteo |
| `crypto_price` | Курс криптовалюты через CoinGecko (без ключа) |
| Память | Резюме и последние сообщения в `data/memory.json` |
| Лог действий | Все запросы, вызовы инструментов и ответы в `logs/actions.jsonl` |

Агент:

- анализирует задачу и выбирает инструмент;
- задаёт уточняющий вопрос, если не хватает параметров;
- не выдумывает курсы, погоду и результаты поиска;
- сохраняет резюме диалога после каждого обращения;
- пишет структурированный лог всех действий.

## Структура проекта

```
tg-agent/
├── main.py                  # точка входа: bot / ask / chat / check / memory
├── agent/
│   ├── config.py            # настройки из .env
│   ├── agent_core.py        # LangChain-агент, память, резюме
│   ├── tools.py             # 8 инструментов
│   ├── memory.py            # атомарное JSON-хранилище
│   ├── logging_utils.py     # логи и маскирование секретов
│   └── telegram_bot.py      # Telegram-интерфейс
├── tests/test_core.py       # офлайн-тесты безопасности и памяти
├── workspace/               # sandbox для файлов и терминала
├── data/memory.json         # память (создаётся автоматически)
├── logs/agent.log           # обычный лог
├── logs/actions.jsonl       # структурированный лог действий
├── requirements.txt
├── .env.example
└── .env                     # ваши ключи (не коммитить)
```

## Быстрый старт

Требуется Python 3.10+. Версии зависимостей зафиксированы в `requirements.txt`
(LangChain 0.3.x — совместим с Python 3.10).

```bash
cd tg-agent
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# откройте .env и заполните OPENAI_API_KEY и BOT_TOKEN
```

Проверка окружения, API и инструментов:

```bash
python main.py check
```

Запуск Telegram-бота:

```bash
python main.py
# или
python main.py bot
```

Остановка — `Ctrl+C`.

## Настройки `.env`

| Переменная | Обязательна | Назначение |
|---|---|---|
| `OPENAI_API_KEY` | да | Ключ OpenAI API |
| `OPENAI_MODEL` | нет | Модель, по умолчанию `gpt-4o-mini` |
| `OPENAI_BASE_URL` | нет | Свой OpenAI-совместимый endpoint |
| `BOT_TOKEN` | да для бота | Токен от [@BotFather](https://t.me/BotFather) |
| `ALLOWED_TELEGRAM_IDS` | рекомендуется | ID пользователей через запятую. Пусто = доступ всем |
| `AGENT_TEMPERATURE` | нет | Температура модели, по умолчанию `0.2` |
| `MAX_HISTORY_MESSAGES` | нет | Сколько последних сообщений передавать модели |
| `MAX_AGENT_ITERATIONS` | нет | Лимит шагов агента |
| `SUMMARY_ENABLED` | нет | Обновлять резюме диалога (по умолчанию `true`) |
| `HTTP_TIMEOUT` | нет | Таймаут HTTP-инструмента, секунды |
| `TERMINAL_TIMEOUT` | нет | Таймаут терминальных команд, секунды |
| `ALLOW_PRIVATE_HTTP` | нет | Разрешить HTTP к localhost/private IP (по умолчанию `false`) |
| `WORKSPACE_DIR`, `DATA_DIR`, `LOGS_DIR` | нет | Переопределение каталогов |

Свой Telegram ID можно узнать у [@userinfobot](https://t.me/userinfobot).
Для личного бота обязательно заполните `ALLOWED_TELEGRAM_IDS`: иначе любой
человек, нашедший бота, сможет выполнять команды на вашем компьютере.

## Использование

### Telegram

Напишите боту в личном чате:

```
Какая погода в Москве?
Сколько стоит Bitcoin в рублях?
Найди последние новости про OpenAI и кратко перескажи.
Запиши в notes.txt список моих задач: ...
Покажи файлы в workspace.
Выполни команду: ls -la
```

Команды бота:

- `/start` — приветствие;
- `/help` — справка и примеры;
- `/memory` — краткое резюме диалога;
- `/reset` — очистить память этого чата;
- `/status` — модель, память, пути.

Бот отвечает в личных чатах. Это сделано намеренно: в группах он не должен
реагировать на каждое сообщение.

### Терминал

Один запрос:

```bash
python main.py ask "Какая погода в Санкт-Петербурге?"
python main.py ask "Сколько стоит Ethereum в евро?"
python main.py ask "Найди документацию LangChain по tools и сохрани ссылки в links.txt"
```

Интерактивный диалог:

```bash
python main.py chat
```

Внутри: `/help`, `/memory`, `/reset`, `/exit`.

Проверка:

```bash
python main.py check
```

Память:

```bash
python main.py memory --all
python main.py memory --chat-id cli
python main.py memory --reset --chat-id cli
python main.py memory --reset --all
```

Список инструментов:

```bash
python main.py tools
```

Тесты (без сетевых запросов):

```bash
python -m unittest discover -s tests -v
```

## Как это работает

```
Пользователь
    │
    ▼
Telegram / CLI
    │
    ▼
AgentCore (LangChain tool-calling agent)
    │  system prompt + резюме + последние сообщения
    ├── web_search
    ├── http_request
    ├── read_file / write_file / list_files
    ├── run_terminal
    ├── get_weather
    └── crypto_price
    │
    ▼
Ответ + обновление memory.json + запись в logs/actions.jsonl
```

1. Агент получает запрос и контекст (резюме + последние сообщения).
2. Модель выбирает инструмент и аргументы.
3. LangChain выполняет инструмент и возвращает результат модели.
4. Цикл повторяется, пока не будет финального ответа (ограничен
   `MAX_AGENT_ITERATIONS`).
5. После ответа модель обновляет краткое резюме диалога.
6. Резюме и сообщения сохраняются в `data/memory.json`.
7. Все шаги пишутся в `logs/actions.jsonl`, человекочитаемый лог — в
   `logs/agent.log`.

### Память

`data/memory.json`:

```json
{
  "version": 1,
  "chats": {
    "123456789": {
      "title": "Alex",
      "turns": 3,
      "summary": "Пользователь интересуется погодой в Москве и курсом Bitcoin...",
      "messages": [
        {"role": "user", "content": "Какая погода в Москве?", "ts": "..."},
        {"role": "assistant", "content": "Погода: Москва...", "ts": "..."}
      ]
    }
  }
}
```

Запись атомарная (временный файл + `os.replace`), повреждённый JSON
автоматически сохраняется как резервная копия и память начинается заново.
Резюме обновляется после каждого обращения (можно отключить
`SUMMARY_ENABLED=false`, тогда используется упрощённое резюме).

### Логи

- `logs/actions.jsonl` — по одной JSON-записи на событие: `user_message`,
  `tool_start`, `tool_end`, `tool_error`, `agent_response`, `summary_error`,
  `unauthorized_access`, `bot_start` и т.д.
- `logs/agent.log` — обычный текстовый лог с ротацией (5 МБ × 3 файла).

Секреты маскируются: ключи `sk-...`, токены Telegram, поля `Authorization`,
`api_key`, `token`, `password` не попадают в лог.

## Инструменты и безопасность

### `get_weather(city)`

1. Geocoding: `https://geocoding-api.open-meteo.com/v1/search?name=...`
2. Погода: `https://api.open-meteo.com/v1/forecast?latitude=...&longitude=...&current_weather=true`

Возвращает температуру, скорость и направление ветра, описание условий WMO,
время наблюдения и источник. Если город не найден — просит уточнить название.

### `crypto_price(coin, currency)`

`https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd`

Понимает тикеры (`btc`, `eth`, `ton`, `sol`, `doge`, ...) и названия
(`bitcoin`, `ethereum`, ...), валюты `usd`, `eur`, `rub`, `gbp` и др.
В коде также есть чистая функция `get_crypto_price(coin, currency) -> float`:
она возвращает число, а инструмент агента `crypto_price` — уже
форматированный ответ с источником и временем.

### `run_terminal(command)`

Это **не полноценный shell**. Запрещены:

- `;`, `|`, `&`, `>`, `<`, `$`, backticks, переводы строк;
- абсолютные пути и переходы `..`;
- симлинки, ведущие за пределы `workspace/`;
- опасные флаги (`-exec`, `-delete`, `-fprint`, `--compress-program` и др.);
- команды вне белого списка.

Разрешены: `pwd`, `ls`, `cat`, `head`, `tail`, `wc`, `grep`, `find`, `echo`,
`date`, `whoami`, `uname`, `df`, `du`, `stat`, `file`, `sort`, `uniq`, `cut`,
`tr`. Команда запускается без `shell=True`, с `cwd=workspace/`, таймаутом и
очищенным окружением (без API-ключей). Расширить список можно в
`agent/tools.py` → `ALLOWED_COMMANDS`, но делайте это осознанно.

### `http_request(...)`

- только `http/https`;
- блокируются localhost, приватные, loopback, link-local и служебные IP
  (защита от SSRF); отключить можно через `ALLOW_PRIVATE_HTTP=true`;
- редиректы проверяются повторно (до 5 штук);
- тело ответа обрезается до 20 000 символов;
- таймаут 3–60 секунд.

### Файлы

Все операции с файлами ограничены каталогом `workspace/`. Абсолютные пути
внутри него разрешены, выход наружу (включая `..` и симлинки) блокируется.
Запись — UTF-8, максимум 1 МБ на файл.

## Примеры задач

- «Какая погода?» → агент спросит город, затем вызовет `get_weather` и вернёт
  текущие данные.
- «Сколько стоит Bitcoin?» → `crypto_price("bitcoin", "usd")`, ответ в USD.
- «Сколько стоит Bitcoin в рублях?» → `crypto_price("bitcoin", "rub")`.
- «Найди последние новости про Python 3.13 и сохрани ссылки в links.txt» →
  `web_search` + `write_file`.
- «Покажи, что лежит в workspace, и посчитай строки в README.md» →
  `list_files` + `run_terminal("wc -l README.md")`.
- «Сделай GET-запрос к https://api.github.com/repos/openai/openai-python и
  покажи звёзды» → `http_request`.
- «Сколько будет 17 × 23?» → ответ без инструментов.

## Диагностика

`python main.py check` проверяет:

- наличие ключей и токена;
- установленные версии пакетов;
- DuckDuckGo, Open-Meteo, CoinGecko, HTTP и файловый sandbox;
- реальный запрос к OpenAI API;
- валидность Telegram-токена через `getMe`.

Типичные проблемы:

| Симптом | Что делать |
|---|---|
| `OPENAI_API_KEY не задан` | Заполните `.env`, перезапустите |
| `401` / `invalid_api_key` | Проверьте ключ, баланс и права проекта |
| `429` от CoinGecko | Лимит бесплатного API, повторите через минуту |
| Пустой поиск DuckDuckGo | Переформулируйте запрос или повторите позже |
| Бот молчит | Проверьте `BOT_TOKEN`, запущен ли процесс, напишите в личку |
| `Conflict: terminated by other getUpdates` | Запущены два экземпляра бота |
| `ALLOWED_TELEGRAM_IDS` неверный | Укажите числовой ID, не username |

## Ограничения

- Бот работает в личных чатах; групповая логика не включена.
- Терминал намеренно ограничен read-only командами.
- Поиск DuckDuckGo может ограничивать частоту запросов.
- Память хранится локально в JSON; для больших объёмов лучше заменить
  `MemoryStore` на SQLite/Redis.
- Для доступа к приватным HTTP-адресам нужно явно выставить
  `ALLOW_PRIVATE_HTTP=true` (не рекомендуется).

## Безопасность

- Не коммитьте `.env`: он уже в `.gitignore`.
- Если ключи или токен случайно попали в публичный репозиторий/чат —
  перевыпустите их (OpenAI key и Telegram bot token).
- Заполните `ALLOWED_TELEGRAM_IDS`, чтобы ботом пользовались только вы.
- Терминальные команды и файлы ограничены `workspace/`; не расширяйте
  белый список без необходимости.
- Логи маскируют секреты, но всё равно не публикуйте `logs/` без проверки.
