<div align="center">

# W1x CLI

**Клавиатурный терминальный клиент для локальных моделей Ollama с инструментами, памятью и запуском Python-кода.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/w1x-cli?style=for-the-badge&logo=pypi&logoColor=white&color=2563EB)](https://pypi.org/project/w1x-cli/)
[![Ollama](https://img.shields.io/badge/Ollama-Compatible-0F172A?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Tests](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/W1bbex/459f378489d53b17ac5961f94e7a5184/raw/w1x-cli.json&style=for-the-badge)](https://github.com/w1bbex/w1x-cli/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](./LICENSE)

</div>

W1x подключается к локальному Ollama и предоставляет интерактивный терминальный интерфейс с потоковым рендерингом Markdown, вызовом инструментов (function calling), долговременной памятью между сессиями и запуском сгенерированного Python-кода в отдельном окне терминала.

## Возможности

- **Каталог и загрузчик моделей (`/pull`, `w1x pull`).** Автоопределение RAM/VRAM, оценка совместимости, фоновая очередь загрузки с отображением скорости и мастер первого запуска.
- **Встроенные инструменты (function calling).** Поиск через DuckDuckGo, расчёты даты/времени и таймзон, безопасный AST-калькулятор на `Decimal` и чтение файлов рабочей папки (`/workspace`).
- **Интерактивный раннер Python (`/testpy`).** Открывает код в отдельной локальной консоли с подтверждением запуска и возвращает лог обратно в контекст модели (выполняется в локальном окружении пользователя, не является песочницей).
- **Долговременная память (`/memory`).** Хранит до 200 фактов между сессиями с базовым стеммингом русского языка и подмешивает релевантные факты в контекст (до 30 фактов целиком или в пределах бюджета контекста).
- **Эргономика терминала.** Потоковый Markdown (`Rich`), фоновый прогрев моделей, сброс VRAM при выходе (`Ctrl+Q`), многострочный ввод (`Shift+Enter`) и эскалация сложных задач в Antigravity CLI (`/agy`).

## Архитектура

| Слой | Назначение |
| :--- | :--- |
| `src/w1x/` | Корень пакета: `config.py`, `logging_setup.py`, `types.py`, `__init__.py`, `__main__.py`, `py.typed` |
| `src/w1x/core/` | Ядро без UI-зависимостей: `engine.py`, `engine_rounds.py`, `turn_stream.py`, `turn_planner.py`, `prompt_prep.py`, `prompts_text.py`, `context_budget.py`, `context_compaction.py`, `token_estimator.py`, `shortcuts.py`, `session.py`, `models.py`, `ollama_client.py`, `pull_manager.py`, `pull_helpers.py`, `catalog.py`, `hardware.py`, `stats.py` |
| `src/w1x/storage/` | Хранение без UI-зависимостей: `chat_store.py`, `memory.py`, `memory_matcher.py` |
| `src/w1x/tools/` | Инструменты без UI-зависимостей: `registry.py`, `search.py`, `datetime_tool.py`, `datetime_parser.py`, `math_tool.py`, `workspace.py`, `python_runner.py`, `subprocess_utils.py`, `antigravity.py` |
| `src/w1x/ui/` | Терминальный интерфейс и ввод: `app.py`, `cli.py`, `commands.py`, `commands_handlers.py`, `presenter.py`, `session_views.py`, `catalog_ui.py`, `catalog_render.py`, `models_ui.py`, `pull_ui.py`, `prompts.py`, `paste_detector.py`, `key_input.py`, `clipboard.py`, `terminal.py`, `testpy.py`, `testpy_runner.py` |
| `tests/`, `scripts/` | Набор тестов `pytest` (включая механические AST-проверки границ слоёв) и утилиты обслуживания |

## Быстрый старт

Требования: установленный [Ollama](https://ollama.com/) и Python 3.10+.

### Установка из PyPI

```bash
pip install --upgrade w1x-cli
```

### Установка из исходников

На Windows можно запустить `install.bat`, либо выполнить вручную:

```bash
git clone https://github.com/w1bbex/w1x-cli.git
cd w1x-cli
python -m venv .venv
# Windows:
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# Linux / macOS:
.venv/bin/python -m pip install -e ".[dev]"
```

## Использование

```bash
w1x                                     # интерактивный чат
w1x -m qwen2.5-coder:7b                 # запуск с выбранной моделью
w1x "как распарсить JSON в Python?"     # одиночный запрос
w1x pull qwen3.5:4b deepseek-r1:7b      # фоновая загрузка моделей в очередь
w1x --config                            # меню настроек (алиас: -c)
w1x --unload                            # выгрузка моделей из VRAM (алиас: -q)
w1x --debug                             # запуск с отладочным логом
```

### Горячие клавиши

| Сочетание | Действие |
| :--- | :--- |
| `Enter` | Отправить сообщение |
| `Shift+Enter` / `Ctrl+Enter` / `Alt+Enter` | Новая строка (многострочный ввод) |
| `Ctrl+Q` | Выход и выгрузка активных моделей из VRAM |
| `Ctrl+S` | Отменить последний запрос, удалить из памяти и вернуть в строку ввода |
| `Ctrl+X` / `Ctrl+C` / `Ctrl+V` / `Ctrl+A` | Вырезать / копировать или остановить генерацию / вставить / выделить всё |
| `Ctrl+Backspace` / `Ctrl+Delete` | Удалить слово слева / справа |
| `Up` / `Down` | История сообщений |

### Команды чата

- `/pull`, `/model`, `/models`, `/unload`, `/free` — управление моделями Ollama и VRAM.
- `/config`, `/status`, `/system [текст]`, `/think [on|off|low|medium|high]`, `/stats` — настройки сессии и режима.
- `/new`, `/clear`, `/undo`, `/retry`, `/cls` — управление историей диалога и экраном.
- `/tools`, `/workspace <путь>`, `/testpy`, `/agy <задача>` — инструменты, локальный запуск Python и эскалация.
- `/memory [all]`, `/forget <текст>` — просмотр и удаление фактов долговременной памяти.
- `/copy`, `/save [имя]`, `/help`, `/exit` (`q`) — экспорт, справка и выход.

## Разработка и проверка

```bash
ruff check .
mypy src/w1x main.py
pytest --cov=w1x --cov-fail-under=85
```

Тесты проверяют AST-калькулятор, изоляцию фоновых воркеров загрузки, атомарное сохранение конфигов и сессий, обработку повреждённых файлов и архитектурные границы.

## Обратная связь и лицензия

Сообщить об ошибке или предложить улучшение можно в [GitHub Issues](https://github.com/w1bbex/w1x-cli/issues) (подробнее в [CONTRIBUTING.md](./CONTRIBUTING.md)).

Проект распространяется под лицензией [MIT](./LICENSE).
