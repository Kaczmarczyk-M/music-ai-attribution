"""Hash kodu, który decyduje o liczbach treningu i log p.

Hash obejmuje moduły z TRAINING_MODULES. Liczy się z drzewa składni bez docstringów, więc komentarz,
docstring albo formatowanie go nie zmieniają. Każda zmiana kodu go zmienia. Moduł partb importowany
przez te moduły musi być w TRAINING_MODULES albo w NUMERIC_FREE_MODULES. Pilnuje tego test.
harness nie wchodzi do hasha, bo jego zmiany w obsłudze kolejki i log p nie ruszają treningu.
Dlatego ziarno i usunięte utwory przebiegu ustala train.train_run.
harness przekazuje specyfikację bez zmian.
"""

from __future__ import annotations

import ast
from pathlib import Path

from partb.fileio import sha256_json

PACKAGE_DIR = Path(__file__).resolve().parent
TRAINING_MODULES = ("config", "dataset", "determinism", "evaluate", "model", "train")
NUMERIC_FREE_MODULES = ("_io", "fileio", "paths")

_DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _is_docstring(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _parse_without_docstrings(text: str) -> ast.Module:
    """Świeże drzewo składni bez docstringów. Pusta po tym treść dostaje pass."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, _DOCSTRING_OWNERS) and node.body and _is_docstring(node.body[0]):
            node.body = node.body[1:] or [ast.Pass()]
    return tree


def source_fingerprint(text: str) -> str:
    """sha256 drzewa składni tekstu źródłowego bez docstringów i komentarzy."""
    tree = _parse_without_docstrings(text)
    return sha256_json(ast.dump(tree, annotate_fields=True, include_attributes=False))


def code_sha256(package_dir: Path = PACKAGE_DIR) -> str:
    """sha256 odcisków modułów treningu z package_dir. Brak modułu to FileNotFoundError."""
    prints: dict[str, str] = {}
    for name in TRAINING_MODULES:
        path = Path(package_dir) / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: brak modułu treningu do hasha kodu")
        prints[name] = source_fingerprint(path.read_text(encoding="utf-8"))
    return sha256_json(prints)
