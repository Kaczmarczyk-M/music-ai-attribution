"""Niezmienne odwzorowanie dla konfiguracji danych.

MappingProxyType nie da się zapiklować, a konfiguracja trafia do procesów roboczych.
FrozenMap da się zapiklować, zahashować i porównać ze zwykłym słownikiem.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any


class FrozenMap(Mapping[Any, Any]):
    """Odwzorowanie tylko do odczytu. Przypisanie klucza albo atrybutu kończy się błędem."""

    __slots__ = ("_lookup",)

    def __init__(self, items: Mapping[Any, Any] | Iterable[tuple[Any, Any]] = ()) -> None:
        pairs = items.items() if isinstance(items, Mapping) else items
        object.__setattr__(self, "_lookup", dict(pairs))

    def __getitem__(self, key: Any) -> Any:
        return self._lookup[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._lookup)

    def __len__(self) -> int:
        return len(self._lookup)

    def __hash__(self) -> int:
        return hash(frozenset(self._lookup.items()))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self.items()) == dict(other.items())
        return NotImplemented

    def __repr__(self) -> str:
        return f"FrozenMap({self._lookup!r})"

    def __reduce__(self) -> tuple[type, tuple[tuple[tuple[Any, Any], ...]]]:
        return (FrozenMap, (tuple(self._lookup.items()),))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMap jest niezmienny")
