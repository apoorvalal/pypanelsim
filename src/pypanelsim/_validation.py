"""Validation shared by components and designs."""

from numbers import Integral


def integer(name: str, value: int, *, minimum: int = 0) -> None:
    """Reject fractional counts and booleans before NumPy uses them as sizes."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {value}")
