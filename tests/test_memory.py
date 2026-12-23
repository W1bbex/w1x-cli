"""Тесты постоянной памяти фактов, карантина повреждённых файлов и миграции."""
import logging
from pathlib import Path

from w1x import config
from w1x.storage import memory
from w1x.storage.memory import load_facts


def test_memory_corrupted_file_moved(tmp_path, monkeypatch):
    """Verify corrupted memory-facts.json is archived to .corrupted.<timestamp>.json and reset."""
    facts_file = tmp_path / "memory-facts.json"
    facts_file.write_text("{broken json syntax: missing quotes", encoding="utf-8")
    monkeypatch.setattr("w1x.storage.memory._get_facts_path", lambda: facts_file)

    res1 = load_facts()
    assert res1 == []
    assert not facts_file.exists()

    corrupted_files = list(tmp_path.glob("memory-facts.corrupted.*.json"))
    assert len(corrupted_files) == 1

    res2 = load_facts()
    assert res2 == []
    corrupted_files_after = list(tmp_path.glob("memory-facts.corrupted.*.json"))
    assert len(corrupted_files_after) == 1


def test_memory_sandbox_redirection(tmp_path, monkeypatch):
    """Verify mutating config paths redirects facts storage without polluting user home."""
    sandbox_facts = tmp_path / "test-facts.json"
    sandbox_chat = tmp_path / "test-chat"

    monkeypatch.setattr(config, "FACTS_PATH", sandbox_facts)
    monkeypatch.setattr(config, "CHAT_DIR", sandbox_chat)

    assert memory._get_facts_path() == sandbox_facts
    assert config.CHAT_DIR == sandbox_chat
    assert memory.load_facts() == []

    memory.save_facts([{"fact": "Test fact", "created_at": "2026-11-04"}])
    assert sandbox_facts.exists()
    assert len(memory.load_facts()) == 1


def test_memory_forget_russian_case_inflection_and_none_safety(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")

    assert memory.remember_fact("У меня есть кот") == "Запомнил: У меня есть кот."
    assert memory.forget_facts("кота") == "Забыл: У меня есть кот."
    assert memory.load_facts() == []

    assert memory.remember_fact(None).startswith("Ошибка:")
    assert memory.memory(None, None).startswith("Ошибка:")
    assert memory.recall_facts(None) == "Постоянная память фактов пуста."
    assert memory.forget_facts(None).startswith("Ошибка:")

    migrated = memory.migrate_explicit_memory([
        {"role": "user", "content": "Запомни: люблю кофе"},
        {"role": "user", "content": "Запомни: люблю кофе"},
    ])
    assert migrated == 1
    assert [item["fact"] for item in memory.load_facts()] == ["люблю кофе"]


def test_memory_load_facts_oserror_does_not_wipe_facts(tmp_path, monkeypatch):
    facts_file = tmp_path / "memory-facts.json"
    facts_file.write_text('[{"id": "abc1", "fact": "секретный факт", "created_at": "t"}]', encoding="utf-8")
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)

    original_read = Path.read_text

    def failing_read(self, *args, **kwargs):
        if self == facts_file:
            raise PermissionError("Access denied by lock")
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read)

    facts, ok = memory.load_facts_with_status()
    assert ok is False
    assert facts == []
    assert memory.load_facts() == []

    remember_res = memory.remember_fact("новый факт")
    assert "Ошибка: не удалось прочитать существующую память" in remember_res

    forget_res = memory.forget_facts("факт")
    assert "Ошибка: не удалось прочитать память" in forget_res

    migrated = memory.migrate_explicit_memory([{"role": "user", "content": "Запомни: факт 2"}])
    assert migrated == 0

    monkeypatch.setattr(Path, "read_text", original_read)
    assert len(memory.load_facts()) == 1
    assert memory.load_facts()[0]["fact"] == "секретный факт"


def test_recall_facts_reports_disk_error_on_oserror(monkeypatch):
    monkeypatch.setattr(memory, "load_facts_with_status", lambda: ([], False))
    res = memory.recall_facts("anything")
    assert "Ошибка: не удалось прочитать файл" in res


def test_load_facts_with_status_handles_oserror_on_exists(tmp_path, monkeypatch):
    fake_file = tmp_path / "protected_facts.json"
    monkeypatch.setattr(config, "FACTS_PATH", fake_file)

    def failing_exists(self):
        raise OSError("Permission denied on directory")

    monkeypatch.setattr(Path, "exists", failing_exists)
    facts, ok = memory.load_facts_with_status()
    assert facts == []
    assert ok is False


def test_memory_rank_facts_and_relevant_block():
    many_facts = [{"fact": f"Факт пользователя номер {i}"} for i in range(35)]
    ranked = memory._rank_facts(many_facts, "номер 5")
    assert any("5" in f for f in ranked)

    # When query has no matches and >5 facts, empty list is returned
    unmatched = memory._rank_facts(many_facts, "совершенно чужое слово")
    assert unmatched == []


def test_memory_migration_runs_only_once_and_persists_flag(tmp_path, monkeypatch):
    fake_config = tmp_path / "config.json"
    fake_facts = tmp_path / "facts.json"
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", fake_config)
    monkeypatch.setattr(config, "FACTS_PATH", fake_facts)

    messages = [
        {"role": "user", "content": "запомни мой город Москва"},
    ]
    migrated = memory.migrate_explicit_memory(messages)
    assert migrated == 1
    assert memory.is_memory_migrated() is True

    # User explicitly forgets the fact
    memory.forget_facts("москва")
    assert len(memory.load_facts()) == 0

    # Second migration must be a no-op and must not resurrect forgotten fact
    migrated_again = memory.migrate_explicit_memory(messages)
    assert migrated_again == 0
    assert len(memory.load_facts()) == 0


def test_is_memory_migrated_fails_closed_on_unreadable_config(tmp_path, monkeypatch):
    bad_cfg = tmp_path / "config.json"
    bad_cfg.write_text("{corrupt", encoding="utf-8")
    facts_file = tmp_path / "facts.json"
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", bad_cfg)
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)

    assert memory.is_memory_migrated() is True
    migrated = memory.migrate_explicit_memory([{"role": "user", "content": "запомни секрет"}])
    assert migrated == 0
    assert memory.load_facts() == []


def test_save_facts_logs_warning_on_os_error(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(config, "atomic_write_text", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))

    with caplog.at_level(logging.WARNING, logger="w1x"):
        ok = memory.save_facts([{"fact": "x", "created_at": "2026-12-10"}])

    assert ok is False
    assert any("Failed to save memory facts" in rec.message for rec in caplog.records)


def test_memory_creates_and_releases_lock_file_around_remember_fact(tmp_path, monkeypatch):
    facts_path = tmp_path / "facts.json"
    monkeypatch.setattr(config, "FACTS_PATH", facts_path)

    res1 = memory.remember_fact("Люблю чёрный чай")
    res2 = memory.remember_fact("Работаю на Windows")

    assert res1 == "Запомнил: Люблю чёрный чай."
    assert res2 == "Запомнил: Работаю на Windows."
    assert (tmp_path / "facts.json.lock").exists()
    assert len(memory.load_facts()) == 2

    def held_lock(*_a, **_kw):
        raise TimeoutError("busy")

    monkeypatch.setattr(memory, "acquire_with_deadline", held_lock)
    res_locked = memory.remember_fact("Новый факт")
    assert res_locked == "Ошибка: файл памяти временно занят другим процессом."


def test_rank_facts_returns_empty_on_unmatched_query_even_with_few_facts(tmp_path, monkeypatch):
    from w1x.core import session
    from w1x.ui import app

    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    assert memory.remember_fact("Моего хомяка зовут Ракета") == "Запомнил: Моего хомяка зовут Ракета."
    assert memory.remember_fact("Живу в Казани") == "Запомнил: Живу в Казани."

    assert memory._rank_facts(memory.load_facts(), "забыл синтаксис декораторов") == []
    assert "нет подходящего факта" in memory.recall_facts("я забыл как работают потоки")

    state = session.SessionState(model="demo", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    assert app._try_memory_shortcut("Я забыл синтаксис декораторов, напомни?", state) is False


def test_forget_facts_does_not_match_short_words_as_substrings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    memory.remember_fact("У меня есть кот")
    memory.remember_fact("Ответ получен от сервера")
    memory.remember_fact("Который сейчас час")

    res = memory.forget_facts("кота")
    assert res == "Забыл: У меня есть кот."
    remaining = [item["fact"] for item in memory.load_facts()]
    assert remaining == ["Ответ получен от сервера", "Который сейчас час"]


def test_extract_remember_and_forget_require_word_boundary_and_delimiter():
    assert memory.extract_remember_request("Запомнил моё имя?") == ""
    assert memory.extract_remember_request("Запомните эту формулу") == ""
    assert memory.extract_forget_request("Забудьте о проблеме") == ""

    assert memory.extract_remember_request("Запомни: люблю зелёный чай") == "люблю зелёный чай"
    assert memory.extract_forget_request("Забудь: старый пароль") == "старый пароль"


def test_migrate_explicit_memory_honors_forget_in_same_history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", tmp_path / "config.json")
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")

    messages = [
        {"role": "user", "content": "Запомни: живу в Омске"},
        {"role": "user", "content": "Запомни: люблю кофе"},
        {"role": "user", "content": "Забудь: живу в Омске"},
    ]
    migrated = memory.migrate_explicit_memory(messages)
    assert migrated == 1
    assert [item["fact"] for item in memory.load_facts()] == ["люблю кофе"]


def test_forget_facts_exact_word_and_ambiguous_id_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    memory.remember_fact("У меня есть кот")
    memory.remember_fact("Рядом котельная и вкусные котлеты")
    memory.remember_fact("Проект номер 1")
    memory.remember_fact("Проект номер 10")
    memory.remember_fact("Проект номер 100")

    assert memory.forget_facts("кота") == "Забыл: У меня есть кот."
    facts_after_cat = [f["fact"] for f in memory.load_facts()]
    assert "Рядом котельная и вкусные котлеты" in facts_after_cat

    # "проект номер 100" must delete ONLY project 100, not 1 or 10
    assert memory.forget_facts("проект номер 100") == "Забыл: Проект номер 100."
    facts_after_100 = [f["fact"] for f in memory.load_facts()]
    assert "Проект номер 1" in facts_after_100
    assert "Проект номер 10" in facts_after_100

    # Ambiguous query matching multiple facts must NOT delete blindly
    ambiguous_res = memory.forget_facts("проект номер")
    assert "Найдено несколько подходящих фактов (2)" in ambiguous_res
    assert len(memory.load_facts()) == 3

    target_id = next(f["id"] for f in memory.load_facts() if f["fact"] == "Проект номер 1")
    assert memory.forget_facts(target_id) == "Забыл: Проект номер 1."
    assert all(f["fact"] != "Проект номер 1" for f in memory.load_facts())


def test_memory_question_and_extract_guards_prevent_garbage_and_false_hijacks(tmp_path, monkeypatch):
    from w1x.core import session
    from w1x.ui import app

    assert memory.extract_remember_request("Запомнишь мой адрес?") == ""
    assert memory.extract_remember_request("Запомни это?") == ""
    assert memory.extract_remember_request("Запомни:") == ""
    assert memory.extract_remember_request("Запомни: ...") == ""

    assert memory.looks_like_memory_question("Помнишь формулу Пифагора?") is False
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    memory.remember_fact("Люблю шоколад")
    state = session.SessionState(model="demo", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    assert app._try_memory_shortcut("Помнишь формулу Пифагора?", state) is False

    # Specific query "что ты помнишь о коте?" with >5 facts must rank, not dump unrelated facts
    for i in range(10):
        memory.remember_fact(f"Случайный факт #{i}")
    memory.remember_fact("Моего кота зовут Барсик")
    for i in range(10, 36):
        memory.remember_fact(f"Другой факт #{i}")
    recalled = memory.recall_facts("Что ты помнишь о коте?")
    assert "Барсик" in recalled


def test_memory_load_facts_rejects_partial_corruption_and_double_checks_under_lock(tmp_path, monkeypatch):
    facts_file = tmp_path / "facts.json"
    facts_file.write_text('[{"fact": "валидный"}, {"bad_entry": 123}]', encoding="utf-8")
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)

    facts, ok = memory.load_facts_with_status()
    assert facts == []
    # Quarantined corrupted partial file instead of silently loading subset
    assert ok is True
    assert not facts_file.exists()
    assert len(list(tmp_path.glob("facts.corrupted.*.json"))) == 1


def test_relevant_memory_block_boundary_29_30_31_and_token_budget(tmp_path, monkeypatch):
    from w1x.core import prompt_prep
    from w1x.core.context_budget import MEMORY_TRUNCATION_MARKER, estimate_tokens

    facts_file = tmp_path / "facts.json"
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)
    for i in range(29):
        memory.remember_fact(f"Запись номер {i}")

    assert memory.DEFAULT_MEMORY_LIMITS.prompt_max_facts == 30
    block_29 = prompt_prep.relevant_memory_block("неизвестный запрос")
    lines_29 = [line for line in block_29.splitlines() if line.startswith("- ")]
    assert len(lines_29) == 29

    memory.remember_fact("Запись номер 29")
    block_30 = prompt_prep.relevant_memory_block("неизвестный запрос")
    lines_30 = [line for line in block_30.splitlines() if line.startswith("- ")]
    assert len(lines_30) == 30

    memory.remember_fact("Запись номер 30")
    assert memory._rank_facts(memory.load_facts(), "неизвестный запрос") == []
    assert "нет подходящего факта" in memory.recall_facts("неизвестный запрос")

    block_31 = prompt_prep.relevant_memory_block("неизвестный запрос")
    lines_31 = [line for line in block_31.splitlines() if line.startswith("- ")]
    assert len(lines_31) == 30
    assert any("Запись номер 30" in line for line in lines_31)

    matched_block = prompt_prep.relevant_memory_block("номер 5")
    matched_lines = [line for line in matched_block.splitlines() if line.startswith("- ")]
    assert len(matched_lines) == 30
    assert "Запись номер 5" in matched_lines[0]

    budgeted_block = prompt_prep.relevant_memory_block("неизвестный запрос", max_tokens=120)
    assert budgeted_block
    assert estimate_tokens(budgeted_block) <= 120
    assert MEMORY_TRUNCATION_MARKER in budgeted_block
    assert prompt_prep.relevant_memory_block("неизвестный запрос", max_tokens=0) == ""

    custom_limits = memory.MemoryLimits(prompt_max_facts=5, recall_ranked_limit=2)
    custom_block = prompt_prep.relevant_memory_block("номер 5", limits=custom_limits)
    custom_lines = [line for line in custom_block.splitlines() if line.startswith("- ")]
    assert len(custom_lines) == 5
    assert "Запись номер 5" in custom_lines[0]


def test_memory_error_paths_dispatch_and_id_prefixes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", None)
    assert memory.load_facts_with_status() == ([], False)
    assert memory.save_facts([{"id": "1", "fact": "x"}]) is False

    facts_file = tmp_path / "facts.json"
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)
    facts_file.write_text('{"not": "a list"}', encoding="utf-8")
    assert memory.load_facts_with_status() == ([], True)
    assert len(list(tmp_path.glob("facts.corrupted.*.json"))) == 1

    # Reentrant lock depth path
    with memory._facts_file_lock(facts_file):
        with memory._facts_file_lock(facts_file):
            assert memory.memory("remember", "Люблю чай") == "Запомнил: Люблю чай."

    assert memory.remember_fact("Люблю чай") == "Уже помню: Люблю чай."
    assert "не должен быть длиннее" in memory.remember_fact("x" * 501)
    assert "Люблю чай" in memory.memory("recall", "чай")
    assert memory.forget_facts("несуществующий термин") == "Подходящий факт в памяти не найден."

    fact_id = memory.load_facts()[0]["id"]
    assert memory.memory("forget", f"#{fact_id}") == "Забыл: Люблю чай."
    memory.remember_fact("Люблю кофе")
    fact_id2 = memory.load_facts()[0]["id"]
    assert memory.forget_facts(f"id:{fact_id2}") == "Забыл: Люблю кофе."

    # >10 ambiguous matches show overflow trailer
    for i in range(12):
        memory.remember_fact(f"общий токен запись {i}")
    overflow = memory.forget_facts("общий токен")
    assert "... и ещё 2" in overflow

    monkeypatch.setattr(memory, "save_facts", lambda _facts: False)
    assert memory.remember_fact("не сохранится") == "Ошибка: не удалось сохранить память."
    assert memory.forget_facts("запись 0") == "Ошибка: не удалось обновить память."


def test_memory_lock_and_double_check_error_paths(tmp_path, monkeypatch):
    facts_file = tmp_path / "facts.json"
    facts_file.write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)

    calls = {"n": 0}
    real_read = memory._read_facts_raw

    def flaky_read(path):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_read(path)
        return [{"id": "abcd", "fact": "recovered"}], False

    monkeypatch.setattr(memory, "_read_facts_raw", flaky_read)
    assert memory.load_facts_with_status() == ([{"id": "abcd", "fact": "recovered"}], True)

    calls["n"] = 0

    def oserror_on_second(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("corrupt")
        raise OSError("disk locked")

    monkeypatch.setattr(memory, "_read_facts_raw", oserror_on_second)
    assert memory.load_facts_with_status() == ([], False)

    def timeout_lock(_path, _timeout=5.0):
        raise TimeoutError("busy")

    monkeypatch.setattr(memory, "_facts_file_lock", timeout_lock)
    assert memory.load_facts_with_status() == ([], False)
    assert "временно занят" in memory.forget_facts("кот")
    assert memory.migrate_explicit_memory([{"role": "user", "content": "Запомни: тест"}]) == 0


def test_memory_migration_handles_slash_forget_and_failures(tmp_path, monkeypatch):
    facts_file = tmp_path / "facts.json"
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)
    monkeypatch.setattr(memory, "is_memory_migrated", lambda: False)
    monkeypatch.setattr(memory, "set_memory_migrated", lambda: False)

    messages = [
        {"role": "assistant", "content": "Запомни: игнор"},
        {"role": "user", "content": "Запомни: " + "я" * 501},
        {"role": "user", "content": "Запомни: у меня есть пёс"},
        {"role": "user", "content": "/forget пёс"},
        {"role": "user", "content": "Запомни: люблю джаз"},
        {"role": "user", "content": "/forget несуществующее"},
    ]
    assert memory.migrate_explicit_memory(messages) == 1
    assert [item["fact"] for item in memory.load_facts()] == ["люблю джаз"]

    monkeypatch.setattr(memory, "save_facts", lambda _f: False)
    assert memory.migrate_explicit_memory([{"role": "user", "content": "Запомни: не запишется"}]) == 0
    assert memory.migrate_explicit_memory([]) == 0


def test_forget_facts_disambiguates_unprefixed_hex_and_year_words(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    memory.remember_fact("Отпуск в 2025 году в Сочи")
    memory.remember_fact("Релиз проекта в 2025 году")
    memory.remember_fact("Любимое место cafe Утро")
    memory.remember_fact("Встреча в cafe Вечер")

    res_year = memory.forget_facts("2025")
    assert "Найдено несколько подходящих фактов (2)" in res_year
    res_hex = memory.forget_facts("cafe")
    assert "Найдено несколько подходящих фактов (2)" in res_hex
    assert len(memory.load_facts()) == 4


def test_recall_facts_ranks_topic_when_phrased_with_general_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    memory.remember_fact("Моего кота зовут Барсик")
    for i in range(25):
        memory.remember_fact(f"Другая запись номер {i}")

    for query in (
        "все факты про кота",
        "покажи память про кота",
        "расскажи обо мне и моем коте",
    ):
        recalled = memory.recall_facts(query)
        assert "Барсик" in recalled, query


def test_facts_file_lock_tracks_distinct_paths_when_nested(tmp_path, monkeypatch):
    from contextlib import contextmanager

    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    locked: list[Path] = []
    real_lock = config.file_lock

    @contextmanager
    def spying_lock(target, *args, **kwargs):
        locked.append(Path(target).resolve())
        with real_lock(target, *args, **kwargs):
            yield

    monkeypatch.setattr(config, "file_lock", spying_lock)
    with memory._facts_file_lock(path_a):
        with memory._facts_file_lock(path_a):
            with memory._facts_file_lock(path_b):
                pass
    assert locked == [path_a.resolve(), path_b.resolve()]
