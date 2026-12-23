"""Mechanical AST guardrails for layer boundaries and repository invariants."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROD_TARGETS: tuple[Path, ...] = (ROOT / "src" / "w1x", ROOT / "main.py")
INTERNAL_PACKAGES: frozenset[str] = frozenset({"w1x"})
TESTS_ROOT = ROOT / "tests"
MAX_MODULE_LOC = 500
_SKIP_PARTS = {".venv", "venv", "__pycache__", ".git", ".cache", "build", "dist"}

CLI_PRINT_ALLOWLIST: frozenset[str] = frozenset({"src/w1x/ui/testpy_runner.py"})
ENV_READ_ALLOWLIST: frozenset[str] = frozenset({"src/w1x/config.py"})
LEGACY_OVERSIZED_ALLOWLIST: frozenset[str] = frozenset()
PRIVATE_MODULE_IMPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset()

FORBIDDEN_LAYER_IMPORTS: dict[str, tuple[str, ...]] = {
    "core": ("w1x.ui", "rich", "prompt_toolkit"),
    "storage": ("w1x.core", "w1x.ui", "rich", "prompt_toolkit"),
    "tools": ("w1x.ui", "rich", "prompt_toolkit"),
}


def _iter_prod_files() -> list[Path]:
    files: list[Path] = []
    for target in PROD_TARGETS:
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(
                p for p in target.rglob("*.py")
                if not any(part in _SKIP_PARTS for part in p.parts)
            )
    return sorted(set(files))


def _resolve_import_target(path: Path, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    rel = path.relative_to(ROOT / "src").with_suffix("")
    pkg_parts = list(rel.parts[:-1])
    up = node.level - 1
    if up > 0:
        pkg_parts = pkg_parts[:-up]
    if node.module:
        pkg_parts.extend(node.module.split("."))
    return ".".join(pkg_parts)


def _is_private_identifier(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _check_private_import_node(rel: str, node: ast.AST, violations: list[str]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            if top not in INTERNAL_PACKAGES:
                continue
            for seg in alias.name.split("."):
                if seg and _is_private_identifier(seg) and (rel, seg) not in PRIVATE_MODULE_IMPORT_ALLOWLIST:
                    violations.append(f"{rel}:{node.lineno} imports private module {seg}")
        return
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "__import__":
            violations.append(f"{rel}:{node.lineno} uses dynamic __import__")
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
            violations.append(f"{rel}:{node.lineno} uses dynamic importlib.import_module")
        return
    if not isinstance(node, ast.ImportFrom):
        return
    mod = node.module or ""
    top = mod.split(".", 1)[0]
    if node.level == 0 and top not in INTERNAL_PACKAGES:
        return
    for seg in mod.split("."):
        if seg and _is_private_identifier(seg) and (rel, seg) not in PRIVATE_MODULE_IMPORT_ALLOWLIST:
            violations.append(f"{rel}:{node.lineno} imports from private module {seg}")
    for alias in node.names:
        if _is_private_identifier(alias.name):
            violations.append(f"{rel}:{node.lineno} imports {alias.name}")


def test_no_cross_module_private_imports() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            _check_private_import_node(rel, node, violations)
    assert not violations, f"Cross-module private imports found: {violations}"


def test_no_disallowed_print_calls() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in CLI_PRINT_ALLOWLIST:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                violations.append(f"{rel}:{node.lineno}")
    assert not violations, f"Disallowed print() calls: {violations}"


def test_env_reads_confined_to_config() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in ENV_READ_ALLOWLIST:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        os_aliases: set[str] = {"os"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in {"os", "posix", "nt"}:
                        os_aliases.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in os_aliases
                and node.attr in {"environ", "getenv", "getenvb"}
            ):
                violations.append(f"{rel}:{node.lineno} uses {node.value.id}.{node.attr}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in os_aliases
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in {"environ", "getenv", "getenvb"}
            ):
                violations.append(f"{rel}:{node.lineno} uses getattr({node.args[0].id}, {node.args[1].value!r})")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in {"os", "posix", "nt"}:
                for alias in node.names:
                    if alias.name in {"environ", "getenv", "getenvb"}:
                        violations.append(f"{rel}:{node.lineno} imports {alias.name} from {node.module}")
    assert not violations, f"os.environ/getenv outside config: {violations}"


def test_no_pytest_current_test_in_prod() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if "PYTEST_CURRENT_TEST" in text:
            violations.append(rel)
    assert not violations, f"PYTEST_CURRENT_TEST found in production code: {violations}"


def test_no_unittest_testcase_in_tests() -> None:
    violations: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    base_name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
                    if base_name == "TestCase":
                        violations.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno} {node.name}")
    assert not violations, f"Use pure pytest instead of unittest.TestCase: {violations}"


def test_module_size_within_limit() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in LEGACY_OVERSIZED_ALLOWLIST:
            continue
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc > MAX_MODULE_LOC:
            violations.append(f"{rel} ({loc} LOC > {MAX_MODULE_LOC})")
    assert not violations, f"Oversized modules: {violations}"


def test_layer_import_boundaries() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        parts = path.relative_to(ROOT).parts
        layer = next((part for part in parts[:-1] if part in FORBIDDEN_LAYER_IMPORTS), None)
        if layer is None:
            continue
        forbidden = FORBIDDEN_LAYER_IMPORTS[layer]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_import_target(path, node)
                names = [resolved] if resolved else []
                for alias in node.names:
                    names.append(f"{resolved}.{alias.name}" if resolved else alias.name)
            else:
                continue
            for name in names:
                if any(name == bad or name.startswith(bad + ".") for bad in forbidden):
                    violations.append(f"{rel}:{node.lineno} imports {name}")
    assert not violations, f"Layer boundary violations: {violations}"


def test_all_prod_modules_have_future_annotations() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_future = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        if not has_future:
            violations.append(path.relative_to(ROOT).as_posix())
    assert not violations, f"Missing 'from __future__ import annotations': {violations}"


def _is_dataclass_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Name) and expr.id == "dataclass":
        return True
    return isinstance(expr, ast.Attribute) and expr.attr == "dataclass"


def test_all_dataclasses_use_slots() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for dec in node.decorator_list:
                if _is_dataclass_expr(dec):
                    violations.append(f"{rel}:{node.lineno} {node.name}")
                elif (
                    isinstance(dec, ast.Call)
                    and _is_dataclass_expr(dec.func)
                    and not any(
                        kw.arg == "slots" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in dec.keywords
                    )
                ):
                    violations.append(f"{rel}:{node.lineno} {node.name}")
    assert not violations, f"Dataclasses missing slots=True: {violations}"


def _is_broad_exception_handler(node: ast.ExceptHandler) -> bool:
    if node.type is None:
        return True
    if isinstance(node.type, ast.Name):
        return node.type.id in {"Exception", "BaseException"}
    if isinstance(node.type, ast.Tuple):
        return any(isinstance(elt, ast.Name) and elt.id in {"Exception", "BaseException"} for elt in node.type.elts)
    return False


def _is_silent_except_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Return):
        return stmt.value is None or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
    return False


def test_no_silent_broad_except_handlers() -> None:
    violations: list[str] = []
    for path in _iter_prod_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and _is_broad_exception_handler(node):
                if _is_silent_except_body(node.body):
                    exc_label = ast.unparse(node.type) if node.type else "bare"
                    violations.append(f"{rel}:{node.lineno} except {exc_label}")
    assert not violations, f"Silent broad except handlers found: {violations}"
