"""Każda publiczna funkcja i metoda pakietu partb.data ma docstring."""

from __future__ import annotations

import ast
from pathlib import Path

import partb.data

DATA_DIR = Path(partb.data.__file__).parent


def _public_without_docstring(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = []
    scopes: list[tuple[str, ast.AST]] = [("", tree)]
    while scopes:
        prefix, scope = scopes.pop()
        for node in ast.iter_child_nodes(scope):
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                scopes.append((f"{prefix}{node.name}.", node))
            elif (
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and not node.name.startswith("_")
                and ast.get_docstring(node) is None
            ):
                missing.append(f"{path.name}:{node.lineno} {prefix}{node.name}")
    return missing


def test_public_functions_have_docstrings() -> None:
    missing = [item for path in sorted(DATA_DIR.glob("*.py")) for item in _public_without_docstring(path)]
    assert missing == []
