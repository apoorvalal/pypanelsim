"""Validation shared by components and designs."""

from collections.abc import Iterable
from numbers import Integral


def integer(name: str, value: int, *, minimum: int | None = 0) -> None:
    """Reject fractional counts and booleans before NumPy uses them as sizes."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {value}")


def integers(
    name: str, values: Iterable[int], *, minimum: int | None = 0
) -> tuple[int, ...]:
    """Validate integer sequences without silently rounding their elements."""

    result = tuple(values)
    for index, value in enumerate(result):
        integer(f"{name}[{index}]", value, minimum=minimum)
    return tuple(int(value) for value in result)
