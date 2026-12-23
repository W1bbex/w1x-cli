"""Behavioral security and boundary tests for read-only workspace access."""
from __future__ import annotations

import pytest

from w1x.tools import workspace


@pytest.fixture(autouse=True)
def _restore_workspace() -> None:
    original = workspace.get_file_workspace()
    yield
    if original is None:
        workspace.clear_file_workspace()
    else:
        workspace.set_file_workspace(str(original))


def test_set_file_workspace_rejects_empty_and_file_path(tmp_path) -> None:
    with pytest.raises(ValueError, match="Укажите путь"):
        workspace.set_file_workspace("   ")
    file_path = tmp_path / "single.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="не является папкой"):
        workspace.set_file_workspace(str(file_path))


def test_workspace_requires_selection_and_blocks_traversal_and_secrets(tmp_path) -> None:
    workspace.clear_file_workspace()
    assert "Ошибка доступа" in workspace.list_project_files(".")
    assert "Ошибка доступа" in workspace.read_project_file("a.txt")

    proj = tmp_path / "proj"
    proj.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    (proj / ".env").write_text("KEY=1", encoding="utf-8")
    (proj / "id_rsa").write_text("PRIVATE", encoding="utf-8")
    (proj / "id_ed25519").write_text("PRIVATE", encoding="utf-8")
    (proj / "id_ecdsa").write_text("PRIVATE", encoding="utf-8")
    (proj / "id_dsa").write_text("PRIVATE", encoding="utf-8")
    keys_dir = proj / "keys"
    keys_dir.mkdir()
    (keys_dir / "id_ecdsa").write_text("PRIVATE", encoding="utf-8")
    (proj / "cert.pem").write_text("CERT", encoding="utf-8")
    git_dir = proj / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("git", encoding="utf-8")
    (proj / "ok.txt").write_text("hello", encoding="utf-8")

    workspace.set_file_workspace(str(proj))
    assert "Ошибка доступа" in workspace.read_project_file("../secret.txt")
    assert "Ошибка доступа" in workspace.read_project_file(".env")
    assert "Ошибка доступа" in workspace.read_project_file("id_rsa")
    assert "Ошибка доступа" in workspace.read_project_file("id_ed25519")
    assert "Ошибка доступа" in workspace.read_project_file("id_ecdsa")
    assert "Ошибка доступа" in workspace.read_project_file("id_dsa")
    assert "Ошибка доступа" in workspace.read_project_file("keys/id_ecdsa")
    assert "Ошибка доступа" in workspace.read_project_file("cert.pem")
    assert "Ошибка доступа" in workspace.read_project_file(".git/config")
    assert "id_ecdsa" not in workspace.list_project_files(".")
    assert "id_dsa" not in workspace.list_project_files(".")
    assert "ok.txt" in workspace.read_project_file("ok.txt")


def test_list_and_read_edge_cases(tmp_path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    workspace.set_file_workspace(str(proj))

    assert workspace.list_project_files(".") == "В выбранной папке файлов не найдено."
    assert workspace.list_project_files("missing-dir") == "Ошибка: папка не существует."
    assert workspace.read_project_file("missing.txt") == "Ошибка: файл не существует."

    # Binary file rejection
    bin_file = proj / "data.bin"
    bin_file.write_bytes(b"abc\x00def")
    assert "бинарный" in workspace.read_project_file("data.bin")

    # Oversized file (> 2 MB) rejection
    big_file = proj / "big.txt"
    big_file.write_bytes(b"x" * 2_000_001)
    assert "больше 2 МБ" in workspace.read_project_file("big.txt")

    # Truncation at 16000 chars
    long_file = proj / "long.txt"
    long_file.write_text("a" * 16_500, encoding="utf-8")
    content = workspace.read_project_file("long.txt")
    assert "обрезан до 16000 символов" in content

    # File count limit at 200 entries
    many_dir = proj / "many"
    many_dir.mkdir()
    for i in range(205):
        (many_dir / f"f{i:03d}.txt").write_text("1", encoding="utf-8")
    listing = workspace.list_project_files("many")
    assert "ограничен 200 файлами" in listing

    # project_files dispatcher
    assert "Файлы проекта" in workspace.project_files("list", "many")
    assert "обрезан" in workspace.project_files("READ", "long.txt")
    assert "list или read" in workspace.project_files("delete", "ok.txt")


def test_list_project_files_reports_only_skipped_objects(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "locked.py").write_text("x", encoding="utf-8")
    workspace.set_file_workspace(str(proj))
    orig_resolve = workspace.Path.resolve

    def fail_locked(self, *args, **kwargs):
        if self.name == "locked.py" and kwargs.get("strict"):
            raise PermissionError("denied")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(workspace.Path, "resolve", fail_locked)
    out = workspace.list_project_files(".")
    assert "доступных файлов не найдено" in out
    assert "Пропущено недоступных объектов: 1" in out


def test_workspace_blocks_ntfs_stream_and_trailing_dot_space_bypasses(tmp_path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "sub").mkdir()
    workspace.set_file_workspace(str(proj))

    for bad_path in (
        "secret.pem.",
        "secret.pem ",
        "secret.pem::$DATA",
        "sub/secret.key.",
        "sub/secret.key::$DATA",
        "secret.p12 ",
        "id_rsa.",
        "id_rsa::$DATA",
        ".env.",
    ):
        assert "Ошибка доступа" in workspace.read_project_file(bad_path), bad_path


def test_workspace_exact_200_files_not_marked_truncated(tmp_path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    exact_dir = proj / "exact200"
    exact_dir.mkdir()
    for i in range(200):
        (exact_dir / f"f{i:03d}.txt").write_text("1", encoding="utf-8")
    workspace.set_file_workspace(str(proj))

    listing = workspace.list_project_files("exact200")
    assert "ограничен 200 файлами" not in listing

    (exact_dir / "f200.txt").write_text("1", encoding="utf-8")
    listing_over = workspace.list_project_files("exact200")
    assert "ограничен 200 файлами" in listing_over


def test_workspace_handles_oserror_on_exists_and_bounded_read_after_stat(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    target = proj / "grow.txt"
    target.write_bytes(b"a" * 2_000_001)
    workspace.set_file_workspace(str(proj))

    import stat as stat_mod

    orig_stat = workspace.Path.stat

    class FakeStat:
        st_mode = stat_mod.S_IFREG | 0o644
        st_size = 0

    def fake_stat(self, *args, **kwargs):
        if self == target.resolve():
            return FakeStat()
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(workspace.Path, "stat", fake_stat)
    assert "больше 2 МБ" in workspace.read_project_file("grow.txt")

    def boom_exists(self):
        if self == (proj / "locked").resolve():
            raise PermissionError("denied")
        return False

    monkeypatch.setattr(workspace.Path, "exists", boom_exists)
    assert "Ошибка доступа" in workspace.list_project_files("locked")
    assert "Ошибка чтения" in workspace.read_project_file("locked")
