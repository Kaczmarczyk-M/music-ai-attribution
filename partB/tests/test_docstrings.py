"""Każdy moduł pakietu partb, razem z partb.data i partb.analysis, ma docstring modułu.

Funkcje i klasy nie muszą mieć docstringu. Docstring piszę tam, gdzie mówi coś ponad nazwę
i sygnaturę: jednostki, kształty, niezmienniki albo powód wyboru metody.
"""

from __future__ import annotations

import ast
from pathlib import Path

import partb

PACKAGE_DIR = Path(partb.__file__).parent


def test_every_module_has_docstring() -> None:
    paths = sorted(PACKAGE_DIR.rglob("*.py"))
    missing = [
        str(path.relative_to(PACKAGE_DIR))
        for path in paths
        if ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) is None
    ]
    assert paths
    assert missing == []
