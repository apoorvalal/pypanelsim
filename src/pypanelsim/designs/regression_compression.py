"""Designs adapted from the regression-compression projects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from .._immutable import FrozenMapping
from .._validation import integer
from ..assignments import Logit, RandomCohort, RandomStaggered
from ..core import Dimensions
from ..effects import CohortEventTime, Constant, EventTime, RandomUnit, RandomWalk
from ..outcomes import ARMA, LowRankFactors, Sum, TwoWayFixedEffects, UnitTrend
from ..simulator import Design

_ANSCOMBE_DESIGNS = FrozenMapping(
    {
        "zero": "Zero effect with one adoption cohort",
        "unit": "Zero-mean unit heterogeneity with one cohort",
        "time": "Zero-mean event-time heterogeneity with one cohort",
        "cohort_time": "Zero-mean cohort and event-time heterogeneity",
    }
)


@dataclass(frozen=True, slots=True)
class RegressionCompressionConfig:
    """Parameters for the large additive, trend, and AR(1) panel law."""

    n_units: int = 1_000
    n_periods: int = 35
    adoption_period: int = 15
    n_treated: int | None = None
    effect_profile: str = "concave"
    max_effect: float = 1.0
    heterogeneous_effects: bool = False
    unit_effect_scale: float = 5.0
    time_effect_scale: float = 2.0
    unit_trend_scale: float = 0.01
    error_scale: float = 2.0
    error_rho: float = 0.7

    def __post_init__(self) -> None:
        integer("n_units", self.n_units, minimum=None)
        integer("n_periods", self.n_periods, minimum=None)
        integer("adoption_period", self.adoption_period, minimum=None)
        if self.n_treated is not None:
            integer("n_treated", self.n_treated, minimum=None)
        if self.n_units <= 1 or self.n_periods <= 1:
            raise ValueError("panel dimensions must exceed one")
        if not 0 <= self.adoption_period < self.n_periods:
            raise ValueError("adoption_period must lie inside the panel")
        if self.n_treated is not None and not 0 < self.n_treated < self.n_units:
            raise ValueError("n_treated must lie between zero and n_units")
        if self.effect_profile not in {
            "constant",
            "linear",
            "concave",
            "positive_then_negative",
            "exponential",
            "sinusoidal",
            "random_walk",
        }:
            raise ValueError("unknown regression-compression effect profile")
        for name in (
            "unit_effect_scale",
            "time_effect_scale",
            "unit_trend_scale",
            "error_scale",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not np.isfinite(self.error_rho) or abs(self.error_rho) >= 1.0:
            raise ValueError("error_rho must lie strictly between -1 and 1")
        if not np.isfinite(self.max_effect):
            raise ValueError("max_effect must be finite")

    @property
    def dimensions(self) -> Dimensions:
        return Dimensions(self.n_units, self.n_periods)


@dataclass(frozen=True, slots=True)
class AnscombeConfig:
    """Parameters for the longitudinal Anscombe quartet."""

    n_units: int = 1_000
    n_periods: int = 20
    first_adoption: int = 10
    second_adoption: int = 15
    rank: int = 3
    noise_scale: float = 0.1
    unit_trend_scale: float = 0.01

    def __post_init__(self) -> None:
        integer("n_units", self.n_units, minimum=None)
        integer("n_periods", self.n_periods, minimum=None)
        integer("first_adoption", self.first_adoption, minimum=None)
        integer("second_adoption", self.second_adoption, minimum=None)
        integer("rank", self.rank, minimum=None)
        if self.n_units < 4 or self.n_units % 4:
            raise ValueError("n_units must be a multiple of four")
        if not 0 <= self.first_adoption < self.second_adoption < self.n_periods:
            raise ValueError("adoption periods must be ordered inside the panel")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        for name in ("noise_scale", "unit_trend_scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def dimensions(self) -> Dimensions:
        return Dimensions(self.n_units, self.n_periods)


def _effect_profile(config: RegressionCompressionConfig):
    length = config.n_periods - config.adoption_period
    maximum = config.max_effect
    name = config.effect_profile
    if name == "random_walk":
        return RandomWalk(maximum)

    bounds = (0.5, 1.5) if config.heterogeneous_effects else None
    return EventTime(
        partial(_compression_profile, length=length, maximum=maximum, name=name),
        unit_multiplier_bounds=bounds,
        name=f"regression_compression_{name}",
    )


def _compression_profile(
    event_time: np.ndarray, *, length: int, maximum: float, name: str
) -> np.ndarray:
    event = np.asarray(event_time, dtype=int)
    if name == "constant":
        path = np.full(length, maximum)
    elif name == "linear":
        path = np.linspace(0.0, maximum, length)
    elif name == "concave":
        position = np.arange(1, length + 1)
        path = maximum * 0.5 * np.log(2.0 * position / length + 1.0)
    elif name == "positive_then_negative":
        midpoint = length // 2
        path = np.concatenate(
            (
                np.linspace(0.0, maximum, midpoint),
                np.linspace(maximum, -maximum, length - midpoint),
            )
        )
    elif name == "exponential":
        path = maximum * (1.0 - np.exp(-np.linspace(0.0, 5.0, length)))
    else:
        path = maximum * np.sin(np.linspace(0.0, 2.0 * np.pi, length))
    return path[np.minimum(event, length - 1)]


def regression_compression(
    *, config: RegressionCompressionConfig | None = None
) -> Design:
    """Build the large-panel TWFE compression benchmark."""

    resolved = RegressionCompressionConfig() if config is None else config
    if resolved.n_treated is None:
        assignment = Logit(
            adoption_period=resolved.adoption_period,
            intercept=0.0,
            observable_coefficients=(),
            unobservable_coefficients=(),
        )
    else:
        assignment = RandomCohort(resolved.n_treated, resolved.adoption_period)
    innovation_scale = resolved.error_scale * np.sqrt(1.0 - resolved.error_rho**2)
    outcome = Sum(
        (
            TwoWayFixedEffects(
                resolved.unit_effect_scale,
                resolved.time_effect_scale,
                0.0,
            ),
            UnitTrend(resolved.unit_trend_scale),
            ARMA(
                (resolved.error_rho,),
                innovation_scale=innovation_scale,
            ),
        )
    )
    return Design(
        name=f"regression_compression_{resolved.effect_profile}",
        n_units=resolved.dimensions.n_units,
        n_periods=resolved.dimensions.n_periods,
        assignment=assignment,
        outcome=outcome,
        effect=_effect_profile(resolved),
    )


@dataclass(frozen=True)
class _IndexedPath:
    path: np.ndarray

    def __call__(self, event_time: np.ndarray) -> np.ndarray:
        event = np.asarray(event_time, dtype=int)
        return self.path[np.minimum(event, self.path.size - 1)]


def anscombe(
    name: str,
    *,
    config: AnscombeConfig | None = None,
) -> Design:
    """Build one member of the longitudinal Anscombe quartet."""

    if name not in _ANSCOMBE_DESIGNS:
        available = ", ".join(_ANSCOMBE_DESIGNS)
        raise KeyError(f"unknown Anscombe design {name!r}; available: {available}")
    resolved = AnscombeConfig() if config is None else config
    outcome = Sum(
        (
            LowRankFactors(
                rank=resolved.rank,
                loading_scale=0.2,
                factor_scale=0.1,
                noise_scale=resolved.noise_scale,
                distribution="uniform",
            ),
            UnitTrend(resolved.unit_trend_scale),
        )
    )
    if name == "cohort_time":
        assignment = RandomStaggered(
            (resolved.first_adoption, resolved.second_adoption),
            (resolved.n_units // 4, resolved.n_units // 4),
        )
        profiles = {
            resolved.first_adoption: np.linspace(
                -0.25, 0.25, resolved.n_periods - resolved.first_adoption
            ),
            resolved.second_adoption: np.linspace(
                -0.75, 0.75, resolved.n_periods - resolved.second_adoption
            ),
        }
        effect = CohortEventTime(profiles)
    else:
        assignment = RandomCohort(resolved.n_units // 2, resolved.first_adoption)
        if name == "zero":
            effect = Constant(0.0)
        elif name == "unit":
            effect = RandomUnit(0.0, 0.25)
        else:
            path = np.linspace(-0.5, 0.5, resolved.n_periods - resolved.first_adoption)
            effect = EventTime(_IndexedPath(path), name="anscombe_time")
    return Design(
        name=f"regression_compression_anscombe_{name}",
        n_units=resolved.dimensions.n_units,
        n_periods=resolved.dimensions.n_periods,
        assignment=assignment,
        outcome=outcome,
        effect=effect,
    )
