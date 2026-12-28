"""Outcomes for panel simulation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from ._immutable import FrozenMapping
from ._validation import integer
from .core import (
    Draw,
    OutcomeModel,
    SimulationContext,
)
from .data import FloatMatrix

OutcomeCallable = Callable[[SimulationContext, np.random.Generator], Draw | FloatMatrix]


class Outcome:
    """Outcome models can be added and multiplied by finite scalar weights."""

    __slots__ = ()

    def __add__(self, other: OutcomeModel) -> Sum:
        return Sum((self, other))

    def __radd__(self, other: object) -> Outcome:
        if isinstance(other, (int, float)) and other == 0:
            return self
        return NotImplemented

    def __mul__(self, weight: float) -> Sum:
        return Sum((self,), weights=(weight,))

    def __rmul__(self, weight: float) -> Sum:
        return self * weight


@dataclass(frozen=True, slots=True)
class HuberContamination:
    """Replace a fraction of Gaussian innovations by a wider Gaussian law.

    For clean SD sigma and multiplier k, add an independent centered shock
    of variance (k**2 - 1) * sigma**2 with probability epsilon. This couples
    the two simulations while giving selected errors total SD k * sigma.
    In unit scope one indicator and signed shock persist across all dates.
    """

    epsilon: float
    scale_multiplier: float = 10.0
    scope: str = "cell"

    def __post_init__(self) -> None:
        for name in ("epsilon", "scale_multiplier"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if self.scale_multiplier <= 1:
            raise ValueError("scale_multiplier must exceed one")
        if self.scope not in ("cell", "unit"):
            raise ValueError("scope must be 'cell' or 'unit'")

    def shocks(
        self, shape: tuple[int, int], rng: np.random.Generator, *, scale: float
    ) -> Draw:
        """Draw additive shocks only, given a clean SD. Zero epsilon consumes no RNG."""
        n, t = shape
        integer("n_units", n, minimum=1)
        integer("n_periods", t, minimum=1)
        if isinstance(scale, bool) or not isinstance(scale, Real):
            raise TypeError("scale must be a real number")
        _finite_nonnegative("scale", scale)
        _check_contamination(self, scale)
        size = (n, 1) if self.scope == "unit" else (n, t)
        if self.epsilon:
            k = float(self.scale_multiplier)
            sd = float(scale) * (np.sqrt(k - 1) * np.sqrt(k + 1))
            mask = rng.random(size) < self.epsilon
            shocks = np.where(mask, rng.normal(scale=sd, size=size), 0.0)
        else:
            mask = np.zeros(size, dtype=bool)
            shocks = np.zeros(size)
        return Draw(
            np.broadcast_to(shocks, shape),
            {
                "mask": np.broadcast_to(mask, shape),
                "epsilon": self.epsilon,
                "scale_multiplier": self.scale_multiplier,
                "scope": self.scope,
                "scale": scale,
            },
        )


def _check_contamination(law: HuberContamination | None, scale: float) -> None:
    if law is None:
        return
    if not isinstance(law, HuberContamination):
        raise TypeError("contamination must be HuberContamination or None")
    if law.epsilon:
        gross_sd = float(scale) * float(law.scale_multiplier)
        if not 0 < gross_sd < float("inf"):
            raise ValueError("active contamination requires a positive finite gross SD")


def _innovations(
    rng: np.random.Generator,
    shape: tuple[int, int],
    scale: float,
    contamination: HuberContamination | None,
) -> tuple[FloatMatrix, dict[str, Any]]:
    clean = rng.normal(scale=scale, size=shape)
    if contamination is None or contamination.epsilon == 0:
        return clean, {}
    draw = contamination.shocks(shape, rng, scale=scale)
    truth = {**draw.metadata, "clean_innovations": clean, "shocks": draw.values}
    return clean + draw.values, {"contamination": truth}


@dataclass(frozen=True, slots=True)
class TwoWayFixedEffects(Outcome):
    """Gaussian additive unit and time factors plus idiosyncratic noise.

    The untreated outcome law is

    ``Y0[i, t] = alpha[i] + gamma[t] + error[i, t]``.

    Its systematic conditional-mean matrix has rank at most two and is exactly
    a two-way fixed-effects outcome model.
    """

    unit_effect_scale: float = 1.0
    time_effect_scale: float = 1.0
    noise_scale: float = 0.0
    contamination: HuberContamination | None = None

    def __post_init__(self) -> None:
        for name in ("unit_effect_scale", "time_effect_scale", "noise_scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        _check_contamination(self.contamination, self.noise_scale)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        unit_effects = rng.normal(
            scale=self.unit_effect_scale,
            size=context.dimensions.n_units,
        )
        time_effects = rng.normal(
            scale=self.time_effect_scale,
            size=context.dimensions.n_periods,
        )
        errors, extra = _innovations(
            rng,
            (context.dimensions.n_units, context.dimensions.n_periods),
            self.noise_scale,
            self.contamination,
        )
        values = unit_effects[:, None] + time_effects[None, :] + errors
        return Draw(
            values,
            {
                "kind": "two_way_fixed_effects",
                "unit_effects": unit_effects,
                "time_effects": time_effects,
                "errors": errors,
                "unit_effect_scale": self.unit_effect_scale,
                "time_effect_scale": self.time_effect_scale,
                "noise_scale": self.noise_scale,
                **extra,
            },
        )


@dataclass(frozen=True, slots=True)
class Sum(Outcome):
    """Add reusable untreated-outcome components with optional weights."""

    models: Sequence[OutcomeModel]
    weights: Sequence[float] | None = None

    def __post_init__(self) -> None:
        models = tuple(self.models)
        if not models:
            raise ValueError("models must contain at least one outcome model")
        if not all(isinstance(model, OutcomeModel) for model in models):
            raise TypeError("every model must satisfy OutcomeModel")
        object.__setattr__(self, "models", models)

        if self.weights is None:
            weights = (1.0,) * len(models)
        else:
            weights = tuple(float(value) for value in self.weights)
            if len(weights) != len(models):
                raise ValueError("weights and models must have equal length")
            if not np.all(np.isfinite(weights)):
                raise ValueError("weights must contain only finite values")
        object.__setattr__(self, "weights", weights)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        expected = (context.dimensions.n_units, context.dimensions.n_periods)
        values = np.zeros(expected, dtype=float)
        components: list[Mapping[str, Any]] = []
        for model, weight in zip(self.models, self.weights, strict=True):
            draw = model.generate(context, rng)
            component = np.asarray(draw.values, dtype=float)
            if component.shape != expected:
                raise ValueError(
                    f"{type(model).__name__} must return values with shape {expected}"
                )
            if not np.all(np.isfinite(component)):
                raise ValueError(
                    f"{type(model).__name__} must return only finite values"
                )
            values += weight * component
            components.append(
                FrozenMapping(
                    {
                        "model": type(model).__name__,
                        "weight": weight,
                        **dict(draw.metadata),
                    }
                )
            )
        return Draw(
            values,
            {
                "kind": "sum_outcome",
                "components": tuple(components),
            },
        )


@dataclass(frozen=True, slots=True)
class CallableOutcomeModel(Outcome):
    """Adapt a plain Python callable to the :class:`OutcomeModel` protocol."""

    function: OutcomeCallable
    name: str = "callable_outcome"

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        result = self.function(context, rng)
        if isinstance(result, Draw):
            return result
        return Draw(np.asarray(result, dtype=float), {"kind": self.name})


def _finite_nonnegative(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _coefficient_vector(
    values: Sequence[float], *, expected: int, name: str
) -> np.ndarray:
    coefficients = np.asarray(values, dtype=float)
    if coefficients.shape != (expected,):
        raise ValueError(f"{name} must contain {expected} values")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError(f"{name} must contain only finite values")
    return coefficients


@dataclass(frozen=True, slots=True)
class LinearFeatures(Outcome):
    """Use unit features for levels and unit-specific linear trends."""

    level_coefficients: Sequence[float] = ()
    trend_coefficients: Sequence[float] = ()
    source: str = "observables"
    noise_scale: float = 0.0
    center_time: bool = False

    def __post_init__(self) -> None:
        if self.source not in {"observables", "unobservables"}:
            raise ValueError("source must be 'observables' or 'unobservables'")
        _finite_nonnegative("noise_scale", self.noise_scale)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        features = getattr(context, self.source)
        level = _coefficient_vector(
            self.level_coefficients,
            expected=features.shape[1],
            name="level_coefficients",
        )
        trend = _coefficient_vector(
            self.trend_coefficients,
            expected=features.shape[1],
            name="trend_coefficients",
        )
        time = np.arange(context.dimensions.n_periods, dtype=float)
        if self.center_time:
            time -= time.mean()
        unit_levels = features @ level
        unit_trends = features @ trend
        errors = rng.normal(
            scale=self.noise_scale,
            size=(context.dimensions.n_units, context.dimensions.n_periods),
        )
        values = unit_levels[:, None] + unit_trends[:, None] * time + errors
        return Draw(
            values,
            {
                "kind": "linear_feature",
                "source": self.source,
                "level_coefficients": level,
                "trend_coefficients": trend,
                "unit_levels": unit_levels,
                "unit_trends": unit_trends,
                "errors": errors,
            },
        )


@dataclass(frozen=True, slots=True)
class LowRankFactors(Outcome):
    """Generate a generic rank-k interactive fixed-effects outcome."""

    rank: int = 2
    loading_scale: float = 1.0
    factor_scale: float = 1.0
    noise_scale: float = 0.0
    distribution: str = "normal"
    loading_mean: float = 0.0
    control_loading_mean: float | None = None
    treated_loading_mean: float | None = None
    contamination: HuberContamination | None = None

    def __post_init__(self) -> None:
        integer("rank", self.rank, minimum=None)
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        for name in ("loading_scale", "factor_scale", "noise_scale"):
            _finite_nonnegative(name, getattr(self, name))
        _check_contamination(self.contamination, self.noise_scale)
        if self.distribution not in {"normal", "uniform"}:
            raise ValueError("distribution must be 'normal' or 'uniform'")
        means = (
            self.loading_mean,
            self.control_loading_mean,
            self.treated_loading_mean,
        )
        if any(value is not None and not np.isfinite(value) for value in means):
            raise ValueError("loading means must be finite")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        unit_means = np.full(context.dimensions.n_units, self.loading_mean)
        if self.control_loading_mean is not None:
            unit_means[context.control_units] = self.control_loading_mean
        if self.treated_loading_mean is not None:
            unit_means[context.treated_units] = self.treated_loading_mean
        if self.distribution == "normal":
            loadings = rng.normal(
                loc=unit_means[:, None],
                scale=self.loading_scale,
                size=(context.dimensions.n_units, self.rank),
            )
            factors = rng.normal(
                scale=self.factor_scale,
                size=(context.dimensions.n_periods, self.rank),
            )
        else:
            loadings = rng.uniform(
                -self.loading_scale,
                self.loading_scale,
                size=(context.dimensions.n_units, self.rank),
            )
            loadings += unit_means[:, None]
            factors = rng.uniform(
                -self.factor_scale,
                self.factor_scale,
                size=(context.dimensions.n_periods, self.rank),
            )
        signal = loadings @ factors.T
        errors, extra = _innovations(
            rng, signal.shape, self.noise_scale, self.contamination
        )
        return Draw(
            signal + errors,
            {
                "kind": "low_rank_factor",
                "rank": self.rank,
                "unit_loading_means": unit_means,
                "loadings": loadings,
                "factors": factors,
                "signal": signal,
                "errors": errors,
                **extra,
            },
        )


@dataclass(frozen=True, slots=True)
class UnitTrend(Outcome):
    """Generate unit-specific linear trends."""

    scale: float = 1.0
    center_time: bool = False

    def __post_init__(self) -> None:
        _finite_nonnegative("scale", self.scale)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        slopes = rng.normal(scale=self.scale, size=context.dimensions.n_units)
        time = np.arange(context.dimensions.n_periods, dtype=float)
        if self.center_time:
            time -= time.mean()
        return Draw(
            slopes[:, None] * time,
            {"kind": "unit_trend", "slopes": slopes, "time_scores": time},
        )


@dataclass(frozen=True, slots=True)
class UnitPosition(Outcome):
    """Generate unit levels around a linear position-dependent mean."""

    location_start: float = 0.0
    location_stop: float = 2.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.location_start) or not np.isfinite(self.location_stop):
            raise ValueError("locations must be finite")
        _finite_nonnegative("scale", self.scale)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        means = np.linspace(
            self.location_start,
            self.location_stop,
            context.dimensions.n_units,
            endpoint=False,
        )
        means += (self.location_stop - self.location_start) / context.dimensions.n_units
        levels = rng.normal(means, self.scale)
        values = np.broadcast_to(
            levels[:, None],
            (context.dimensions.n_units, context.dimensions.n_periods),
        )
        return Draw(
            values,
            {
                "kind": "unit_position",
                "unit_means": means,
                "unit_levels": levels,
            },
        )


@dataclass(frozen=True, slots=True)
class PeriodicTime(Outcome):
    """Repeat a fixed finite time-effect pattern across the panel."""

    pattern: Sequence[float] = (-0.1, 0.1, 0.0, 0.0, 0.1, 0.5, 0.5)
    scale: float = 1.0

    def __post_init__(self) -> None:
        pattern = tuple(float(value) for value in self.pattern)
        if not pattern or not np.all(np.isfinite(pattern)):
            raise ValueError("pattern must contain finite values")
        if not np.isfinite(self.scale):
            raise ValueError("scale must be finite")
        object.__setattr__(self, "pattern", pattern)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        del rng
        repeated = np.resize(
            np.asarray(self.pattern, dtype=float), context.dimensions.n_periods
        )
        repeated *= self.scale
        values = np.broadcast_to(
            repeated, (context.dimensions.n_units, context.dimensions.n_periods)
        )
        return Draw(
            values,
            {"kind": "periodic_time", "time_effects": repeated},
        )


@dataclass(frozen=True, slots=True)
class ARMA(Outcome):
    """Generate independent unit-level ARMA error paths."""

    ar_coefficients: Sequence[float] = (0.7,)
    ma_coefficients: Sequence[float] = ()
    innovation_scale: float = 1.0
    burn_in: int = 100
    contamination: HuberContamination | None = None

    def __post_init__(self) -> None:
        integer("burn_in", self.burn_in, minimum=None)
        ar = tuple(float(value) for value in self.ar_coefficients)
        ma = tuple(float(value) for value in self.ma_coefficients)
        if not np.all(np.isfinite(ar)) or not np.all(np.isfinite(ma)):
            raise ValueError("ARMA coefficients must be finite")
        _finite_nonnegative("innovation_scale", self.innovation_scale)
        _check_contamination(self.contamination, self.innovation_scale)
        if self.burn_in < 0:
            raise ValueError("burn_in must be nonnegative")
        object.__setattr__(self, "ar_coefficients", ar)
        object.__setattr__(self, "ma_coefficients", ma)

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        ar = np.asarray(self.ar_coefficients, dtype=float)
        ma = np.asarray(self.ma_coefficients, dtype=float)
        total = context.dimensions.n_periods + self.burn_in
        innovations, extra = _innovations(
            rng,
            (context.dimensions.n_units, total),
            self.innovation_scale,
            self.contamination,
        )
        paths = np.zeros_like(innovations)
        for period in range(total):
            paths[:, period] = innovations[:, period]
            for lag, coefficient in enumerate(ar, start=1):
                if period >= lag:
                    paths[:, period] += coefficient * paths[:, period - lag]
            for lag, coefficient in enumerate(ma, start=1):
                if period >= lag:
                    paths[:, period] += coefficient * innovations[:, period - lag]
        values = paths[:, self.burn_in :]
        return Draw(
            values,
            {
                "kind": "arma_error",
                "ar_coefficients": ar,
                "ma_coefficients": ma,
                "innovations": innovations,
                **extra,
            },
        )


@dataclass(frozen=True, slots=True)
class RandomARMA(Outcome):
    """Draw one stationary ARMA specification shared by all unit paths."""

    max_ar_order: int = 2
    max_ma_order: int = 2
    ar_bound: float = 0.5
    ma_bound: float = 0.5
    innovation_scale: float = 1.0
    burn_in: int = 100
    contamination: HuberContamination | None = None

    def __post_init__(self) -> None:
        integer("max_ar_order", self.max_ar_order, minimum=None)
        integer("max_ma_order", self.max_ma_order, minimum=None)
        integer("burn_in", self.burn_in, minimum=None)
        if self.max_ar_order <= 0 or self.max_ma_order <= 0:
            raise ValueError("maximum ARMA orders must be positive")
        for name in ("ar_bound", "ma_bound", "innovation_scale"):
            _finite_nonnegative(name, getattr(self, name))
        _check_contamination(self.contamination, self.innovation_scale)
        if self.burn_in < 0:
            raise ValueError("burn_in must be nonnegative")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        ar_order = int(rng.integers(1, self.max_ar_order + 1))
        ma_order = int(rng.integers(1, self.max_ma_order + 1))
        for _ in range(10_000):
            ar = rng.uniform(-self.ar_bound, self.ar_bound, ar_order)
            if np.abs(ar).sum() < 1.0:
                break
        else:
            raise ValueError(
                "could not draw stationary AR coefficients within 10,000 attempts"
            )
        ma = rng.uniform(-self.ma_bound, self.ma_bound, ma_order)
        draw = ARMA(
            tuple(ar),
            tuple(ma),
            innovation_scale=self.innovation_scale,
            burn_in=self.burn_in,
            contamination=self.contamination,
        ).generate(context, rng)
        return Draw(
            draw.values,
            {
                **dict(draw.metadata),
                "kind": "random_arma_error",
                "selected_ar_order": ar_order,
                "selected_ma_order": ma_order,
            },
        )


@dataclass(frozen=True, slots=True)
class ClusteredTrend(Outcome):
    """Generate latent groups whose members share a linear time slope."""

    n_clusters: int = 5
    slope_scale: float = 1.0
    within_cluster_scale: float = 0.0
    center_distribution: str = "normal"
    center_time: bool = False

    def __post_init__(self) -> None:
        integer("n_clusters", self.n_clusters, minimum=None)
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        _finite_nonnegative("slope_scale", self.slope_scale)
        _finite_nonnegative("within_cluster_scale", self.within_cluster_scale)
        if self.center_distribution not in {"normal", "uniform"}:
            raise ValueError("center_distribution must be 'normal' or 'uniform'")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        clusters = rng.integers(0, self.n_clusters, size=context.dimensions.n_units)
        if self.center_distribution == "normal":
            slopes = rng.normal(scale=self.slope_scale, size=self.n_clusters)
        else:
            slopes = rng.uniform(
                -self.slope_scale, self.slope_scale, size=self.n_clusters
            )
        unit_slopes = slopes[clusters] + rng.normal(
            scale=self.within_cluster_scale, size=context.dimensions.n_units
        )
        time = np.arange(context.dimensions.n_periods, dtype=float)
        if self.center_time:
            time -= time.mean()
        values = unit_slopes[:, None] * time
        return Draw(
            values,
            {
                "kind": "clustered_trend",
                "cluster_assignments": clusters,
                "cluster_slopes": slopes,
                "unit_slopes": unit_slopes,
            },
        )


@dataclass(frozen=True, slots=True)
class LatentSelection(Outcome):
    """Outcome law from the ATT-DML latent-selection factor experiment."""

    stable: bool = False
    noise_scale: float = 0.1
    trend_loading_bounds: tuple[float, float] = (0.1, 0.5)

    def __post_init__(self) -> None:
        _finite_nonnegative("noise_scale", self.noise_scale)
        lower, upper = self.trend_loading_bounds
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError("trend_loading_bounds must be finite and ordered")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        if context.unobservables.shape[1] < 1:
            raise ValueError("LatentSelection requires one latent feature")
        latent = context.unobservables[:, 0]
        time = np.arange(1, context.dimensions.n_periods + 1, dtype=float)
        if self.stable:
            loadings = np.ones(context.dimensions.n_periods)
            signal = latent[:, None] + 0.1 * time
        else:
            lower, upper = self.trend_loading_bounds
            loadings = rng.uniform(lower, upper, context.dimensions.n_periods)
            signal = latent[:, None] * (loadings * time)[None, :]
        errors = rng.normal(
            scale=self.noise_scale,
            size=(context.dimensions.n_units, context.dimensions.n_periods),
        )
        return Draw(
            signal + errors,
            {
                "kind": "latent_selection",
                "stable": self.stable,
                "time_loadings": loadings,
                "signal": signal,
                "errors": errors,
            },
        )


@dataclass(frozen=True, slots=True)
class ObservationLaw:
    """Draw untreated outcomes conditional on a latent panel.

    For Bernoulli and beta outcomes, the logit of the conditional mean is
    intercept + slope * z. For counts, the same index gives the log mean.
    Set n_pre to standardize the latent matrix using only the first n_pre
    periods (SD of at least 1e-8). Otherwise z is the original matrix.
    The log rate is bounded below by -10 and the rate above by max_rate.
    Logits are clipped to [-12, 12] and beta means are further restricted
    to [0.01, 0.99]. The negative binomial
    variance is mean + mean**2 / dispersion.

    Calling draw directly allows several observation laws to share one
    latent panel. Use LinkedOutcome to include this law in a Design.
    """

    family: str
    intercept: float = 0.0
    slope: float = 1.0
    n_pre: int | None = None
    precision: float = 30.0
    dispersion: float = 2.0
    max_rate: float = 50.0

    def __post_init__(self) -> None:
        if self.family not in ("bernoulli", "poisson", "beta", "negative_binomial"):
            raise ValueError(f"Unknown observation family {self.family!r}")
        if self.n_pre is not None:
            integer("n_pre", self.n_pre, minimum=1)
        for name in ("intercept", "slope", "precision", "dispersion", "max_rate"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
        if self.precision <= 0 or self.dispersion <= 0:
            raise ValueError("precision and dispersion must be positive")
        if not np.exp(-10.0) <= self.max_rate < 1e18:
            raise ValueError("max_rate must be between exp(-10) and 1e18")

    def draw(self, latent: FloatMatrix, rng: np.random.Generator) -> Draw:
        z = np.asarray(latent, dtype=float)
        if z.ndim != 2 or not z.size or not np.isfinite(z).all():
            raise ValueError("latent must be a nonempty finite matrix")
        center, scale = 0.0, 1.0
        if self.n_pre is not None:
            if self.n_pre > z.shape[1]:
                raise ValueError("n_pre exceeds the number of periods")
            pre = z[:, : self.n_pre]
            center, scale = float(pre.mean()), float(pre.std())
            if scale < 1e-8:
                raise ValueError("latent pre-period SD must be at least 1e-8")
            z = (z - center) / scale
        eta = self.intercept + self.slope * z
        if self.family in ("poisson", "negative_binomial"):
            mean = np.exp(np.clip(eta, -10.0, np.log(self.max_rate)))
            if self.family == "poisson":
                values = rng.poisson(mean)
            else:
                r = self.dispersion
                # The gamma mixture remains stable in the Poisson limit,
                # where r/(r + mean) can round to exactly one.
                values = rng.poisson(rng.gamma(r, mean / r))
        else:
            mean = 1.0 / (1.0 + np.exp(-np.clip(eta, -12.0, 12.0)))
            if self.family == "bernoulli":
                values = rng.binomial(1, mean)
            else:
                mean = np.clip(mean, 0.01, 0.99)
                values = rng.beta(mean * self.precision, (1 - mean) * self.precision)
                values = np.clip(values, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return Draw(
            np.asarray(values, dtype=float),
            dict(
                family=self.family,
                latent=np.asarray(latent, dtype=float),
                conditional_mean=mean,
                center=center,
                scale=scale,
                intercept=self.intercept,
                slope=self.slope,
                n_pre=self.n_pre,
                precision=self.precision,
                dispersion=self.dispersion,
                max_rate=self.max_rate,
            ),
        )


@dataclass(frozen=True, slots=True)
class LinkedOutcome(Outcome):
    """Apply a sampling distribution to a latent outcome model.

    Support restrictions apply to untreated outcomes. A Design adds any
    treatment effect on the observed scale after drawing untreated outcomes.
    """

    latent: OutcomeModel
    law: ObservationLaw

    def __post_init__(self) -> None:
        if not isinstance(self.latent, OutcomeModel):
            raise TypeError("latent must satisfy OutcomeModel")
        if not isinstance(self.law, ObservationLaw):
            raise TypeError("law must be an ObservationLaw")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        latent = self.latent.generate(context, rng)
        if np.shape(latent.values) != (
            context.dimensions.n_units,
            context.dimensions.n_periods,
        ):
            raise ValueError("latent outcome shape must match the design")
        observed = self.law.draw(latent.values, rng)
        return Draw(
            observed.values,
            {
                **observed.metadata,
                "kind": "linked_outcome",
                "latent_model": latent.metadata,
            },
        )
