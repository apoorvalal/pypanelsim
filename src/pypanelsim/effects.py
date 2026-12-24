"""Effects for panel simulation."""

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
    EffectModel,
    SimulationContext,
)
from .profiles import ProfileCallable

EffectCallable = Callable[[SimulationContext], Any]


@dataclass(frozen=True, slots=True)
class LinearRamp:
    """Apply ``slope * (event_time + 1)`` starting at adoption (event time zero)."""

    slope: float = 0.2

    def __post_init__(self) -> None:
        if not np.isfinite(self.slope):
            raise ValueError("slope must be finite")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        del rng
        adoption = context.adoption_times
        periods = np.arange(context.dimensions.n_periods)
        event_time = periods[None, :] - adoption[:, None] + 1
        surface = self.slope * np.maximum(event_time, 0)
        return Draw(
            surface * context.treatment,
            {"kind": "linear_ramp", "slope": self.slope, "effect_surface": surface},
        )


@dataclass(frozen=True, slots=True)
class Constant:
    """Apply one constant effect to every treated cell."""

    value: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.value):
            raise ValueError("value must be finite")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        del rng
        surface = np.full(
            (context.dimensions.n_units, context.dimensions.n_periods),
            self.value,
        )
        return Draw(
            surface * context.treatment,
            {"kind": "constant", "value": self.value, "effect_surface": surface},
        )


@dataclass(frozen=True, slots=True)
class CohortEventTime:
    """Apply supplied event-time profiles to absorbing adoption cohorts.

    The mapping keys are zero-based adoption periods. Each value is the full
    post-adoption path beginning at event time zero. Profiles must cover every
    treated cell for their cohort; never-treated units need no entry.
    """

    profiles: Mapping[int, Sequence[float]]

    def __post_init__(self) -> None:
        normalized: dict[int, tuple[float, ...]] = {}
        for raw_period, raw_profile in self.profiles.items():
            integer("profile adoption period", raw_period)
            period = int(raw_period)
            if period < 0:
                raise ValueError("profile adoption periods must be nonnegative")
            if period in normalized:
                raise ValueError("profile adoption periods must be unique")
            profile = np.asarray(raw_profile, dtype=float)
            if profile.ndim != 1 or profile.size == 0:
                raise ValueError("each event-time profile must be nonempty and 1D")
            if not np.all(np.isfinite(profile)):
                raise ValueError("event-time profiles must contain finite values")
            normalized[period] = tuple(float(value) for value in profile)
        if not normalized:
            raise ValueError("profiles must contain at least one adoption cohort")
        object.__setattr__(self, "profiles", FrozenMapping(normalized))

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        del rng
        adoption_times = context.adoption_times
        treated_adoptions = np.unique(adoption_times[context.ever_treated])
        missing = sorted(set(treated_adoptions) - set(self.profiles))
        if missing:
            raise ValueError(f"no event-time profile for adoption periods {missing}")

        effect_surface = np.zeros(
            (context.dimensions.n_units, context.dimensions.n_periods), dtype=float
        )
        frozen_profiles: dict[int, np.ndarray] = {}
        for period, raw_profile in self.profiles.items():
            if period >= context.dimensions.n_periods:
                raise ValueError(
                    f"profile adoption period {period} lies outside the panel"
                )
            required = context.dimensions.n_periods - period
            profile = np.asarray(raw_profile, dtype=float)
            units = np.flatnonzero(adoption_times == period)
            if units.size and profile.size < required:
                raise ValueError(
                    f"profile for adoption period {period} must contain at least "
                    f"{required} values"
                )
            if units.size:
                effect_surface[units, period:] = profile[:required]
            stored = np.array(profile, copy=True)
            stored.setflags(write=False)
            frozen_profiles[period] = stored
        effect_surface.setflags(write=False)
        return Draw(
            effect_surface * context.treatment,
            {
                "kind": "cohort_event_time",
                "profiles": FrozenMapping(frozen_profiles),
                "effect_surface": effect_surface,
            },
        )


@dataclass(frozen=True, slots=True)
class CallableEffect:
    """Turn a callable effect surface into an :class:`EffectModel`.

    The callable receives the shared :class:`SimulationContext` and returns
    a finite scalar, unit vector, time vector, or full unit-by-time surface.
    Normalized effects are realized only in treated cells.
    """

    function: EffectCallable
    name: str = "callable_effect"

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError("function must be callable")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        del rng
        raw_effects = np.asarray(self.function(context), dtype=float)
        n_units = context.dimensions.n_units
        n_periods = context.dimensions.n_periods
        metadata: dict[str, Any] = {"kind": self.name}
        if n_units == n_periods and raw_effects.shape == (n_units,):
            raise ValueError(
                "A one-dimensional effect is ambiguous when n_units == n_periods. "
                "Return shape (n_units, 1) for unit effects or (1, n_periods) "
                "for time effects."
            )
        if raw_effects.ndim == 0:
            unit_effects = np.full(n_units, float(raw_effects), dtype=float)
            effect_surface = np.repeat(unit_effects[:, None], n_periods, axis=1)
            metadata["normalization"] = "scalar"
            metadata["unit_effects"] = unit_effects
        elif raw_effects.shape == (n_units, 1):
            unit_effects = np.array(raw_effects[:, 0], dtype=float, copy=True)
            effect_surface = np.repeat(unit_effects[:, None], n_periods, axis=1)
            metadata["normalization"] = "unit"
            metadata["unit_effects"] = unit_effects
        elif raw_effects.shape == (n_units,):
            unit_effects = np.array(raw_effects, dtype=float, copy=True)
            effect_surface = np.repeat(unit_effects[:, None], n_periods, axis=1)
            metadata["normalization"] = "unit"
            metadata["unit_effects"] = unit_effects
        elif raw_effects.shape == (1, n_periods):
            time_effects = np.array(raw_effects[0], dtype=float, copy=True)
            effect_surface = np.repeat(time_effects[None, :], n_units, axis=0)
            metadata["normalization"] = "time"
            metadata["time_effects"] = time_effects
        elif n_periods != n_units and raw_effects.shape == (n_periods,):
            time_effects = np.array(raw_effects, dtype=float, copy=True)
            effect_surface = np.repeat(time_effects[None, :], n_units, axis=0)
            metadata["normalization"] = "time"
            metadata["time_effects"] = time_effects
        elif raw_effects.shape == (n_units, n_periods):
            effect_surface = np.array(raw_effects, dtype=float, copy=True)
            metadata["normalization"] = "surface"
        else:
            raise ValueError(
                "callable effect must return a scalar or have shape "
                f"({n_units},), ({n_units}, 1), ({n_periods},), "
                f"(1, {n_periods}), or ({n_units}, {n_periods})"
            )
        if not np.all(np.isfinite(effect_surface)):
            raise ValueError("callable effect must contain only finite values")
        metadata["effect_surface"] = effect_surface
        for value in metadata.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        return Draw(
            effect_surface * context.treatment,
            metadata,
        )


@dataclass(frozen=True, slots=True)
class EventTime:
    """Apply a callable profile after adoption with optional unit variation."""

    profile: ProfileCallable
    unit_multiplier_bounds: tuple[float, float] | None = None
    name: str = "event_time_profile"

    def __post_init__(self) -> None:
        if not callable(self.profile):
            raise TypeError("profile must be callable")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if self.unit_multiplier_bounds is not None:
            lower, upper = self.unit_multiplier_bounds
            if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
                raise ValueError("unit_multiplier_bounds must be finite and ordered")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        adoption = context.adoption_times
        periods = np.arange(context.dimensions.n_periods)
        event_time = periods[None, :] - adoption[:, None]
        post_event = np.maximum(event_time, 0)
        base = np.asarray(self.profile(post_event), dtype=float)
        try:
            surface = np.broadcast_to(
                base,
                (context.dimensions.n_units, context.dimensions.n_periods),
            ).astype(float, copy=True)
        except ValueError as error:
            raise ValueError(
                "profile must return a broadcastable effect surface"
            ) from error
        if not np.all(np.isfinite(surface)):
            raise ValueError("profile must return only finite values")
        if self.unit_multiplier_bounds is None:
            multipliers = np.ones(context.dimensions.n_units)
        else:
            lower, upper = self.unit_multiplier_bounds
            multipliers = rng.uniform(lower, upper, context.dimensions.n_units)
        surface *= multipliers[:, None]
        return Draw(
            surface * context.treatment,
            {
                "kind": self.name,
                "effect_surface": surface,
                "unit_multipliers": multipliers,
            },
        )


@dataclass(frozen=True, slots=True)
class RandomUnit:
    """Draw a time-constant treatment effect independently for each unit."""

    mean: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(self.scale) or self.scale < 0.0:
            raise ValueError("scale must be finite and nonnegative")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        unit_effects = rng.normal(
            self.mean, self.scale, size=context.dimensions.n_units
        )
        surface = np.repeat(unit_effects[:, None], context.dimensions.n_periods, axis=1)
        return Draw(
            surface * context.treatment,
            {
                "kind": "random_unit_effect",
                "unit_effects": unit_effects,
                "effect_surface": surface,
            },
        )


@dataclass(frozen=True, slots=True)
class Gaussian:
    """Draw an independent Gaussian treatment effect for each panel cell."""

    mean: float = 1.0
    scale: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(self.scale) or self.scale < 0.0:
            raise ValueError("scale must be finite and nonnegative")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        surface = rng.normal(
            self.mean,
            self.scale,
            size=(context.dimensions.n_units, context.dimensions.n_periods),
        )
        return Draw(
            surface * context.treatment,
            {
                "kind": "gaussian_cell_effect",
                "mean": self.mean,
                "scale": self.scale,
                "effect_surface": surface,
            },
        )


@dataclass(frozen=True, slots=True)
class RandomWalk:
    """Draw one common random-walk profile over event time."""

    innovation_scale: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.innovation_scale) or self.innovation_scale < 0.0:
            raise ValueError("innovation_scale must be finite and nonnegative")

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        if not context.is_absorbing:
            raise ValueError("RandomWalk requires absorbing treatment")
        adoption = context.adoption_times
        treated_adoptions = adoption[context.ever_treated]
        if treated_adoptions.size == 0:
            surface = np.zeros(context.shape)
            return Draw(surface, {"kind": "random_walk", "effect_surface": surface})
        first_adoption = int(treated_adoptions.min())
        max_length = context.dimensions.n_periods - first_adoption
        profile = np.cumsum(rng.normal(scale=self.innovation_scale, size=max_length))
        surface = np.zeros((context.dimensions.n_units, context.dimensions.n_periods))
        for unit in context.treated_units:
            start = int(adoption[unit])
            surface[unit, start:] = profile[: context.dimensions.n_periods - start]
        return Draw(
            surface * context.treatment,
            {
                "kind": "random_walk",
                "profile": profile,
                "effect_surface": surface,
            },
        )


@dataclass(frozen=True, slots=True)
class Calibrated:
    """Calibrate an effect to moments of the realized treated cells.

    With only rms, multiply the whole path by a common factor. With only
    att, shift it to the requested mean. With both, center and scale the
    deviations to achieve both targets. Each treated unit-period has equal
    weight, including under staggered adoption.

    The default mode "full" returns the calibrated surface. For matched
    comparisons, "constant" replaces it with its ATT and "cohort", "unit"
    or "time" returns the corresponding treated-cell group means. Time
    refers to calendar period. Groups without treated observations get a
    zero surface. These projections preserve the ATT but can reduce RMS.
    Use the same simulation seed for all modes of a stochastic effect.
    """

    effect: EffectModel | EffectCallable | float
    rms: float | None = None
    att: float | None = None
    mode: str = "full"

    def __post_init__(self) -> None:
        if isinstance(self.effect, Real) and not isinstance(self.effect, bool):
            object.__setattr__(self, "effect", Constant(float(self.effect)))
        elif not isinstance(self.effect, EffectModel):
            if not callable(self.effect):
                raise TypeError("expected an effect model, a function or a scalar")
            object.__setattr__(self, "effect", CallableEffect(self.effect))
        for name in ("att", "rms"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if self.rms is not None:
            if self.rms < 0:
                raise ValueError("rms must be nonnegative")
            if self.att is not None and abs(self.att) > self.rms:
                raise ValueError("absolute ATT cannot exceed rms")
        if self.mode not in ("full", "constant", "cohort", "unit", "time"):
            raise ValueError(f"unknown calibration mode {self.mode!r}")

    def _transform(self, surface: np.ndarray, mask: np.ndarray) -> np.ndarray:
        treated = surface[mask]
        if self.att is not None:
            # Center the differences first. Subtracting a rounded mean directly
            # loses the variation in almost constant treatment paths.
            surface = surface - treated[0]
            surface = surface - surface[mask].mean()
            treated = surface[mask]
        if self.rms is not None:
            # With both targets, scale the deviations to their required SD.
            target = self.rms
            if self.att is not None and self.rms:
                target *= np.sqrt(1 - (self.att / self.rms) ** 2)
            peak = np.max(np.abs(treated))
            if target == 0:
                surface = np.zeros_like(surface)
            elif peak == 0:
                raise ValueError("effect has no variation to scale to the target")
            else:
                norm = np.sqrt(np.mean((treated / peak) ** 2))
                surface = (surface / peak) * (target / norm)
        if self.att is not None:
            surface = surface + self.att
        return surface

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        mask = context.treatment.astype(bool)
        if not mask.any():
            raise ValueError("calibration requires at least one treated cell")
        draw = self.effect.generate(context, rng)
        values = np.asarray(draw.values, dtype=float)
        surface = np.asarray(draw.metadata.get("effect_surface", values), dtype=float)
        if (
            surface.shape != mask.shape
            or values.shape != mask.shape
            or not np.isfinite(surface).all()
            or not np.allclose(values, surface * mask)
        ):
            raise ValueError("invalid effect surface or realized treatment effects")
        full = self._transform(surface, mask)
        if self.mode == "full":
            result = full
        elif self.mode == "constant":
            result = np.full_like(full, full[mask].mean())
        else:
            units, dates = np.nonzero(mask)
            if self.mode == "time":
                groups = dates
                index = np.arange(mask.shape[1])[None, :]
            else:
                labels = (
                    context.adoption_times
                    if self.mode == "cohort"
                    else np.arange(mask.shape[0])
                )
                groups = labels[units]
                index = labels[:, None]
            counts = np.bincount(groups, minlength=int(index.max()) + 1)
            sums = np.bincount(groups, weights=full[mask], minlength=len(counts))
            means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
            result = np.broadcast_to(means[index], mask.shape)
        return Draw(
            result * mask,
            {
                "kind": "calibrated",
                "mode": self.mode,
                "target_att": self.att,
                "target_rms": self.rms,
                "effect_surface": result,
                "full_surface": full,
                "original": draw.metadata,
            },
        )
