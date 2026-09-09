"""Reusable event-time effect profiles and adapters."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ProfileCallable = Callable[[np.ndarray], np.ndarray]


def constant_profile(event_time: np.ndarray, *, value: float = 1.0) -> np.ndarray:
    """Return a constant post-treatment profile."""

    return np.full(np.asarray(event_time).shape, value, dtype=float)


def linear_profile(event_time: np.ndarray, *, slope: float = 0.2) -> np.ndarray:
    """Return a linear event-time profile starting at one slope unit."""

    return slope * (np.asarray(event_time, dtype=float) + 1.0)


def concave_profile(event_time: np.ndarray, *, height: float = 1.0) -> np.ndarray:
    """Return a normalized logarithmic growth profile."""

    event = np.asarray(event_time, dtype=float)
    return height * np.log1p(event) / np.log1p(max(float(event.max()), 1.0))


def saturating_profile(
    event_time: np.ndarray,
    *,
    height: float = 1.0,
    speed: float = 0.25,
    floor: float = 0.0,
) -> np.ndarray:
    """Return an exponentially saturating post-treatment profile."""

    event = np.asarray(event_time, dtype=float)
    return floor + height * (1.0 - np.exp(-speed * event))


def hump_profile(
    event_time: np.ndarray,
    *,
    height: float = 1.0,
    center: float = 4.0,
    width: float = 2.0,
    floor: float = 0.0,
) -> np.ndarray:
    """Return a Gaussian-shaped response over event time."""

    event = np.asarray(event_time, dtype=float)
    return floor + height * np.exp(-0.5 * ((event - center) / width) ** 2)


def sinusoidal_profile(
    event_time: np.ndarray,
    *,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    phase: float = 0.0,
    offset: float = 0.0,
) -> np.ndarray:
    """Return a sinusoidal event-time response."""

    event = np.asarray(event_time, dtype=float)
    return offset + amplitude * np.sin(frequency * event + phase)
