"""Тесты постоянной памяти фактов, карантина повреждённых файлов и миграции."""
import logging
from pathlib import Path

from w1x import config, memory
from w1x.memory import load_facts


def test_memory_corrupted_file_moved(tmp_path, monkeypatch):
    """Verify corrupted memory-facts.json is archived to .corrupted.<timestamp>.json and reset."""
    facts_file = tmp_path / "memory-facts.json"
    facts_file.write_text("{broken json syntax: missing quotes", encoding="utf-8")
    monkeypatch.setattr("w1x.memory._get_facts_path", lambda: facts_file)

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

    monkeypatch.setattr(memory, "_acquire_with_deadline", held_lock)
    res_locked = memory.remember_fact("Новый факт")
    assert res_locked == "Ошибка: файл памяти временно занят другим процессом."
