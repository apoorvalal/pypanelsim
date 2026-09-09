"""Simulation orchestration independent of estimator libraries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any

import numpy as np

from ._immutable import freeze
from .assignments import NeverTreated
from .core import (
    AssignmentContext,
    AssignmentModel,
    Dimensions,
    EffectModel,
    OutcomeModel,
    RandomStreams,
    SimulationContext,
    TimeFeatureModel,
    UnitFeatureModel,
    resolve_rng,
)
from .data import FloatMatrix, Panel
from .effects import CallableEffect, Constant, EffectCallable
from .outcomes import CallableOutcomeModel, OutcomeCallable, TwoWayFixedEffects


def _merge_annotations(
    *sources: Mapping[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for source in sources:
        conflicts = set(merged).intersection(source)
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise ValueError(f"duplicate annotation names: {names}")
        merged.update(source)
    return merged


def _component_matrix(
    values: FloatMatrix,
    *,
    dimensions: Dimensions,
    name: str,
) -> FloatMatrix:
    array = np.asarray(values, dtype=float)
    expected = (dimensions.n_units, dimensions.n_periods)
    if array.shape != expected:
        raise ValueError(f"{name} must have shape {expected}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _component_feature_matrix(
    values: FloatMatrix,
    *,
    n_units: int,
    name: str,
) -> FloatMatrix:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] != n_units:
        raise ValueError(f"{name} must have shape (n_units, n_features)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True, slots=True, kw_only=True, repr=False, eq=False)
class Design:
    """A reusable panel simulation specification.

    An outcome function accepts ``(context, rng)``. An effect can be a model,
    a number, or a function of ``context``. Seeds belong to ``simulate`` and
    ``replicates``, so the same design can be drawn repeatedly.
    """

    n_units: int
    n_periods: int
    assignment: AssignmentModel = field(default_factory=NeverTreated)
    outcome: OutcomeModel | OutcomeCallable = field(
        default_factory=lambda: TwoWayFixedEffects(noise_scale=1.0)
    )
    effect: EffectModel | EffectCallable | float = 0.0
    name: str = "custom"
    features: UnitFeatureModel | None = None
    time_features: TimeFeatureModel | None = None
    unit_ids: Sequence[Any] | None = None
    time_ids: Sequence[Any] | None = None
    unit_annotations: Mapping[str, Any] = field(default_factory=dict)
    time_annotations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Dimensions(self.n_units, self.n_periods)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not callable(getattr(self.assignment, "assign", None)):
            raise TypeError("assignment must have an assign(context, rng) method")
        if not callable(getattr(self.outcome, "generate", None)):
            if not callable(self.outcome):
                raise TypeError(
                    "outcome must be a model or a function of (context, rng)"
                )
            object.__setattr__(self, "outcome", CallableOutcomeModel(self.outcome))
        if isinstance(self.effect, Real) and not isinstance(self.effect, bool):
            object.__setattr__(self, "effect", Constant(float(self.effect)))
        if not isinstance(self.effect, EffectModel):
            if not callable(self.effect):
                raise TypeError(
                    "effect must be a model, a number, or a function of context"
                )
            object.__setattr__(
                self,
                "effect",
                CallableEffect(self.effect),
            )
        for name in ("features", "time_features"):
            model = getattr(self, name)
            if model is not None and not callable(getattr(model, "generate", None)):
                raise TypeError(f"{name} must have a generate(dimensions, rng) method")
        for name in ("unit_annotations", "time_annotations", "unit_ids", "time_ids"):
            object.__setattr__(self, name, freeze(getattr(self, name)))

    @property
    def dimensions(self) -> Dimensions:
        """Dimensions supplied to custom components."""

        return Dimensions(self.n_units, self.n_periods)

    def replace(self, **changes: Any) -> Design:
        """Return a new design with selected fields changed.

        For example, ``design.replace(effect=2.0)`` changes only the treatment
        effect. Use ``dataclasses.replace`` for fields in nested models.
        """

        return replace(self, **changes)

    def __repr__(self) -> str:
        return (
            f"Design(name={self.name!r}, n_units={self.n_units}, "
            f"n_periods={self.n_periods}, assignment={type(self.assignment).__name__}, "
            f"outcome={type(self.outcome).__name__}, "
            f"effect={type(self.effect).__name__})"
        )

    def simulate(
        self,
        *,
        seed: int | np.random.SeedSequence | None = None,
        rng: np.random.Generator | None = None,
        streams: RandomStreams | None = None,
    ) -> Panel:
        """Draw one panel using an explicit seed or generator."""

        if streams is not None and (seed is not None or rng is not None):
            raise ValueError("provide seed, rng, or streams, not more than one")
        if streams is None and rng is not None:
            generator = resolve_rng(seed=seed, rng=rng)
            generators = {
                name: generator
                for name in (
                    "features",
                    "assignment",
                    "time_features",
                    "outcome",
                    "effect",
                )
            }
        else:
            if streams is None:
                streams = RandomStreams.from_seed(seed)
            if not isinstance(streams, RandomStreams):
                raise TypeError("streams must be core.RandomStreams")
            generators = streams.generators()
        if self.features is None:
            assignment_context = AssignmentContext(self.dimensions)
            feature_metadata = None
            estimator_observables = assignment_context.observables
            feature_unit_annotations: Mapping[str, Any] = {}
        else:
            feature_draw = self.features.generate(
                self.dimensions, generators["features"]
            )
            assignment_context = AssignmentContext(
                self.dimensions,
                feature_draw.observables,
                feature_draw.unobservables,
                feature_draw.metadata,
            )
            feature_metadata = {
                "model": type(self.features).__name__,
                **dict(feature_draw.metadata),
                "unobservables": assignment_context.unobservables,
            }
            estimator_observables = (
                assignment_context.observables
                if feature_draw.estimator_observables is None
                else _component_feature_matrix(
                    feature_draw.estimator_observables,
                    n_units=self.dimensions.n_units,
                    name="estimator_observables",
                )
            )
            feature_unit_annotations = feature_draw.unit_annotations
        assignment_draw = self.assignment.assign(
            assignment_context, generators["assignment"]
        )
        treatment = _component_matrix(
            assignment_draw.values,
            dimensions=self.dimensions,
            name="assignment",
        )
        if self.time_features is None:
            time_feature_draw = None
        else:
            time_feature_draw = self.time_features.generate(
                self.dimensions, generators["time_features"]
            )
        context = SimulationContext(
            dimensions=self.dimensions,
            treatment=treatment,
            observables=assignment_context.observables,
            unobservables=assignment_context.unobservables,
            feature_metadata=assignment_context.feature_metadata,
            time_features=(
                None if time_feature_draw is None else time_feature_draw.values
            ),
            time_feature_metadata=(
                {} if time_feature_draw is None else time_feature_draw.metadata
            ),
        )
        outcome_draw = self.outcome.generate(context, generators["outcome"])
        untreated = _component_matrix(
            outcome_draw.values,
            dimensions=self.dimensions,
            name="untreated outcome",
        )
        effect_draw = self.effect.generate(context, generators["effect"])
        effect = _component_matrix(
            effect_draw.values,
            dimensions=self.dimensions,
            name="treatment effect",
        )
        if not np.allclose(effect[treatment == 0.0], 0.0):
            raise ValueError("effect model returned nonzero effects when untreated")
        effect_surface = _component_matrix(
            effect_draw.metadata.get("effect_surface", effect),
            dimensions=self.dimensions,
            name="effect surface",
        )
        if not np.allclose(effect, effect_surface * treatment):
            raise ValueError(
                "effect model values must equal its effect_surface times treatment"
            )

        metadata = {
            "simulator": {
                "name": self.name,
                "dimensions": {
                    "n_units": self.dimensions.n_units,
                    "n_periods": self.dimensions.n_periods,
                },
            },
            "assignment": {
                "model": type(self.assignment).__name__,
                **dict(assignment_draw.metadata),
            },
            "outcome": {
                "model": type(self.outcome).__name__,
                **dict(outcome_draw.metadata),
            },
            "effect": {
                "model": type(self.effect).__name__,
                **dict(effect_draw.metadata),
            },
        }
        if feature_metadata is not None:
            metadata["features"] = feature_metadata
        if time_feature_draw is not None:
            metadata["time_features"] = {
                "model": type(self.time_features).__name__,
                **dict(time_feature_draw.metadata),
                "values": context.time_features,
            }

        observable_names = assignment_context.feature_metadata.get(
            "observable_names", None
        )
        if self.features is not None and feature_draw.estimator_observables is not None:
            observable_names = assignment_context.feature_metadata.get(
                "estimator_observable_names", observable_names
            )
        ever_treated = np.any(treatment == 1.0, axis=1)
        assignment_annotations: dict[str, Any] = {"ever_treated": ever_treated}
        if np.all(np.diff(treatment, axis=1) >= 0.0):
            adoption_times = np.full(self.n_units, self.n_periods, dtype=np.int64)
            adoption_times[ever_treated] = np.argmax(
                treatment[ever_treated] == 1.0, axis=1
            )
            assignment_annotations["adoption_period"] = adoption_times
        if "assigned_categories" in assignment_draw.metadata:
            assignment_annotations["assignment_category"] = assignment_draw.metadata[
                "assigned_categories"
            ]
        unit_annotations = _merge_annotations(
            self.unit_annotations,
            feature_unit_annotations,
            assignment_annotations,
        )
        time_feature_annotations = (
            {} if time_feature_draw is None else time_feature_draw.time_annotations
        )
        time_annotations = _merge_annotations(
            self.time_annotations,
            time_feature_annotations,
        )
        return Panel(
            outcome=untreated + effect,
            treatment=treatment,
            untreated_outcome=untreated,
            treatment_effect=effect,
            effect_surface=effect_surface,
            name=self.name,
            metadata=metadata,
            unit_covariates=estimator_observables,
            unit_covariate_names=observable_names,
            unit_ids=self.unit_ids,
            time_ids=self.time_ids,
            unit_annotations=unit_annotations,
            time_annotations=time_annotations,
        )

    def replicates(
        self,
        n: int,
        *,
        seed: int | np.random.SeedSequence | None = None,
    ) -> Iterator[Panel]:
        """Yield ``n`` independent panels without storing them all in memory.

        Reusing a seed repeats the sequence. An input SeedSequence is never
        advanced. Increasing ``n`` keeps the earlier draws unchanged.
        """

        from ._validation import integer

        integer("n", n, minimum=1)
        sequence = (
            np.random.SeedSequence(**seed.state)
            if isinstance(seed, np.random.SeedSequence)
            else np.random.SeedSequence(seed)
        )
        for _ in range(n):
            yield self.simulate(seed=sequence.spawn(1)[0])
