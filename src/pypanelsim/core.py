"""Core for panel simulation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ._validation import integer
from .data import FloatMatrix, IntVector


@dataclass(frozen=True, slots=True)
class Dimensions:
    """The rectangular dimensions of a simulated panel."""

    n_units: int = 200
    n_periods: int = 50

    def __post_init__(self) -> None:
        integer("n_units", self.n_units, minimum=1)
        integer("n_periods", self.n_periods, minimum=1)


@dataclass(frozen=True, slots=True)
class Draw:
    """One matrix produced by a simulation component."""

    values: FloatMatrix
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UnitFeatures:
    """Observed covariates and latent unit features shared by DGP components."""

    observables: FloatMatrix
    unobservables: FloatMatrix
    metadata: Mapping[str, Any] = field(default_factory=dict)
    estimator_observables: FloatMatrix | None = None
    unit_annotations: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TimeFeatures:
    """Time-varying features shared by outcome and effect components."""

    values: FloatMatrix
    metadata: Mapping[str, Any] = field(default_factory=dict)
    time_annotations: Mapping[str, Any] = field(default_factory=dict)


def _unit_feature_matrix(
    value: Any | None,
    *,
    n_units: int,
    name: str,
) -> FloatMatrix:
    if value is None:
        array = np.empty((n_units, 0), dtype=float)
    else:
        array = np.array(value, dtype=float, copy=True)
    if array.ndim != 2 or array.shape[0] != n_units:
        raise ValueError(f"{name} must have shape (n_units, n_features)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _time_feature_matrix(
    value: Any | None,
    *,
    n_periods: int,
    name: str,
) -> FloatMatrix:
    if value is None:
        array = np.empty((n_periods, 0), dtype=float)
    else:
        array = np.array(value, dtype=float, copy=True)
    if array.ndim != 2 or array.shape[0] != n_periods:
        raise ValueError(f"{name} must have shape (n_periods, n_features)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class AssignmentContext:
    """Dimensions and unit features available to an assignment mechanism."""

    dimensions: Dimensions
    observables: FloatMatrix | None = None
    unobservables: FloatMatrix | None = None
    feature_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observables",
            _unit_feature_matrix(
                self.observables,
                n_units=self.dimensions.n_units,
                name="observables",
            ),
        )
        object.__setattr__(
            self,
            "unobservables",
            _unit_feature_matrix(
                self.unobservables,
                n_units=self.dimensions.n_units,
                name="unobservables",
            ),
        )
        object.__setattr__(
            self,
            "feature_metadata",
            MappingProxyType(dict(self.feature_metadata)),
        )

    @property
    def n_units(self) -> int:
        """Proxy the unit count for legacy assignment components."""

        return self.dimensions.n_units

    @property
    def n_periods(self) -> int:
        """Proxy the period count for legacy assignment components."""

        return self.dimensions.n_periods


@dataclass(frozen=True, slots=True)
class SimulationContext:
    """Dimensions and realized treatment passed to outcome and effect models."""

    dimensions: Dimensions
    treatment: FloatMatrix
    observables: FloatMatrix | None = None
    unobservables: FloatMatrix | None = None
    feature_metadata: Mapping[str, Any] = field(default_factory=dict)
    time_features: FloatMatrix | None = None
    time_feature_metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_units(self) -> int:
        return self.dimensions.n_units

    @property
    def n_periods(self) -> int:
        return self.dimensions.n_periods

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_units, self.n_periods)

    def __post_init__(self) -> None:
        treatment = np.array(self.treatment, dtype=float, copy=True)
        expected = (self.dimensions.n_units, self.dimensions.n_periods)
        if treatment.shape != expected:
            raise ValueError(f"treatment must have shape {expected}")
        if not np.all(np.isfinite(treatment)):
            raise ValueError("treatment must contain only finite values")
        if not np.all((treatment == 0.0) | (treatment == 1.0)):
            raise ValueError("treatment must contain only zero and one")
        treatment.setflags(write=False)
        object.__setattr__(self, "treatment", treatment)
        object.__setattr__(
            self,
            "observables",
            _unit_feature_matrix(
                self.observables,
                n_units=self.dimensions.n_units,
                name="observables",
            ),
        )
        object.__setattr__(
            self,
            "unobservables",
            _unit_feature_matrix(
                self.unobservables,
                n_units=self.dimensions.n_units,
                name="unobservables",
            ),
        )
        object.__setattr__(
            self,
            "feature_metadata",
            MappingProxyType(dict(self.feature_metadata)),
        )
        object.__setattr__(
            self,
            "time_features",
            _time_feature_matrix(
                self.time_features,
                n_periods=self.dimensions.n_periods,
                name="time_features",
            ),
        )
        object.__setattr__(
            self,
            "time_feature_metadata",
            MappingProxyType(dict(self.time_feature_metadata)),
        )

    @property
    def ever_treated(self) -> np.ndarray:
        """Return a unit-level mask for units treated at least once."""

        return np.any(self.treatment == 1.0, axis=1)

    @property
    def treated_units(self) -> IntVector:
        """Return integer positions of ever-treated units."""

        return np.flatnonzero(self.ever_treated).astype(np.int64, copy=False)

    @property
    def control_units(self) -> IntVector:
        """Return integer positions of never-treated units."""

        return np.flatnonzero(~self.ever_treated).astype(np.int64, copy=False)

    @property
    def is_absorbing(self) -> bool:
        """Return whether treatment never switches off after adoption."""

        return bool(np.all(np.diff(self.treatment, axis=1) >= 0.0))

    @property
    def adoption_times(self) -> IntVector:
        """Return first-treatment positions; never-treated units use the horizon."""

        if not self.is_absorbing:
            raise ValueError("adoption_times requires absorbing treatment")
        times = np.full(
            self.dimensions.n_units, self.dimensions.n_periods, dtype=np.int64
        )
        treated = self.ever_treated
        times[treated] = np.argmax(self.treatment[treated] == 1.0, axis=1)
        return times


@runtime_checkable
class AssignmentModel(Protocol):
    """Protocol for treatment-assignment components."""

    def assign(
        self,
        context: AssignmentContext | Dimensions,
        rng: np.random.Generator,
    ) -> Draw:
        """Draw a treatment matrix."""


@runtime_checkable
class UnitFeatureModel(Protocol):
    """Protocol for shared observed and latent unit features."""

    def generate(
        self, dimensions: Dimensions, rng: np.random.Generator
    ) -> UnitFeatures:
        """Draw unit features before treatment assignment."""


@runtime_checkable
class TimeFeatureModel(Protocol):
    """Protocol for time-varying features shared by DGP components."""

    def generate(
        self, dimensions: Dimensions, rng: np.random.Generator
    ) -> TimeFeatures:
        """Draw one feature row per panel period."""


@runtime_checkable
class OutcomeModel(Protocol):
    """Protocol for untreated-outcome components."""

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        """Draw an untreated-outcome matrix."""


@runtime_checkable
class EffectModel(Protocol):
    """Protocol for realized treatment-effect components."""

    def generate(self, context: SimulationContext, rng: np.random.Generator) -> Draw:
        """Draw a treatment-effect matrix that is zero when untreated."""


SeedInput = int | np.random.SeedSequence | None


def resolve_rng(
    *,
    seed: int | np.random.SeedSequence | None = None,
    rng: np.random.Generator | None = None,
) -> np.random.Generator:
    """Return one explicit NumPy generator and reject ambiguous RNG input."""

    if seed is not None and rng is not None:
        raise ValueError("provide seed or rng, not both")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        return rng
    return np.random.default_rng(seed)


@dataclass(frozen=True, slots=True)
class RandomStreams:
    """Named component seeds for stable, independently editable DGP streams.

    Use :meth:`from_seed` to spawn all five streams from one root seed. This
    separation prevents a new outcome component from changing assignment or
    feature draws. ``Design.simulate(seed=...)`` uses these streams by default.
    Pass ``rng=...`` to intentionally use one shared generator.
    """

    features: SeedInput = None
    assignment: SeedInput = None
    time_features: SeedInput = None
    outcome: SeedInput = None
    effect: SeedInput = None

    @classmethod
    def from_seed(cls, seed: SeedInput = None) -> RandomStreams:
        """Spawn reproducible named streams from one root seed."""

        sequence = (
            np.random.SeedSequence(**seed.state)
            if isinstance(seed, np.random.SeedSequence)
            else np.random.SeedSequence(seed)
        )
        children = sequence.spawn(5)
        return cls(*children)

    def generators(self) -> Mapping[str, np.random.Generator]:
        """Return a fresh generator for each named component."""

        return {
            "features": np.random.default_rng(self.features),
            "assignment": np.random.default_rng(self.assignment),
            "time_features": np.random.default_rng(self.time_features),
            "outcome": np.random.default_rng(self.outcome),
            "effect": np.random.default_rng(self.effect),
        }
