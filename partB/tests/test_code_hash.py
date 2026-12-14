"""Testy hasha kodu, który wpływa na liczby treningu i log p."""

import ast
import shutil
from pathlib import Path

import pytest

from partb import code_hash


def _copy_package(tmp_path: Path) -> Path:
    target = tmp_path / "partb"
    target.mkdir()
    for name in code_hash.TRAINING_MODULES:
        shutil.copy(code_hash.PACKAGE_DIR / f"{name}.py", target / f"{name}.py")
    return target


def test_code_hash_is_stable_hex(tmp_path: Path) -> None:
    first = code_hash.code_sha256()
    assert first == code_hash.code_sha256()
    assert len(first) == 64 and int(first, 16) >= 0
    assert code_hash.code_sha256(_copy_package(tmp_path)) == first


def test_comments_docstrings_and_formatting_do_not_change_hash(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    before = code_hash.code_sha256(package)
    train_py = package / "train.py"
    text = train_py.read_text(encoding="utf-8")
    edited = text.replace('"""Trening GPT', '"""Inny opis.\n\nTrening GPT', 1)
    edited = edited.replace("ADAM_EPS = 1e-8", "ADAM_EPS = (\n    1e-8  # komentarz\n)", 1)
    assert edited != text
    train_py.write_text(edited, encoding="utf-8")
    assert code_hash.code_sha256(package) == before


def test_code_change_changes_hash(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    before = code_hash.code_sha256(package)
    train_py = package / "train.py"
    text = train_py.read_text(encoding="utf-8")
    train_py.write_text(text.replace("ADAM_EPS = 1e-8", "ADAM_EPS = 1e-6", 1), encoding="utf-8")
    assert code_hash.code_sha256(package) != before


def test_missing_module_raises(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    (package / "model.py").unlink()
    with pytest.raises(FileNotFoundError, match="model.py"):
        code_hash.code_sha256(package)


def _partb_imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("partb"):
            parts = node.module.split(".")
            if len(parts) > 1:
                found.add(parts[1])
            else:
                found.update(alias.name for alias in node.names)
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[1] for a in node.names if a.name.startswith("partb."))
    return found


def test_every_partb_import_of_training_code_is_classified() -> None:
    """Nowy moduł importowany przez kod treningu musi trafić do hasha albo na listę bez wpływu na liczby."""
    known = set(code_hash.TRAINING_MODULES) | set(code_hash.NUMERIC_FREE_MODULES)
    for name in code_hash.TRAINING_MODULES:
        imported = _partb_imports(code_hash.PACKAGE_DIR / f"{name}.py")
        assert imported <= known, f"{name}.py importuje {sorted(imported - known)}"
