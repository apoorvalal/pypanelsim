"""Immutable mappings that can cross process boundaries."""

from collections.abc import Iterator, Mapping
from typing import Any, Generic, TypeVar

import numpy as np

K = TypeVar("K")
V = TypeVar("V")


class FrozenMapping(Mapping[K, V], Generic[K, V]):
    """Read-only snapshot of a mapping, with normal pickle support."""

    __slots__ = ("_data",)

    def __init__(self, values: Mapping[K, V]) -> None:
        self._data = {key: freeze(value) for key, value in values.items()}

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenMapping(keys={tuple(self._data)})"

    def __reduce__(self):
        return (type(self), (self._data,))


def freeze(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        result = np.array(value, copy=True)
        result.setflags(write=False)
        return result
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (tuple, list)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(item) for item in value)
    return value
