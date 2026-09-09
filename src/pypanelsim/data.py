"""Validated data containers for synthetic panels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float64]
IntVector = NDArray[np.int64]


def _readonly_matrix(value: Any, *, name: str) -> FloatMatrix:
    array = np.array(value, dtype=float, copy=True)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _readonly_ids(value: Any, *, length: int, name: str) -> NDArray[Any]:
    array = np.array(value, copy=True)
    if array.ndim != 1 or array.size != length:
        raise ValueError(f"{name} must be one-dimensional with length {length}")
    if np.unique(array).size != length:
        raise ValueError(f"{name} must contain unique values")
    array.setflags(write=False)
    return array


def _readonly_unit_covariates(value: Any | None, *, n_units: int) -> FloatMatrix:
    if value is None:
        array = np.empty((n_units, 0), dtype=float)
    else:
        array = np.array(value, dtype=float, copy=True)
    if array.ndim != 2 or array.shape[0] != n_units:
        raise ValueError("unit_covariates must have shape (n_units, n_covariates)")
    if not np.all(np.isfinite(array)):
        raise ValueError("unit_covariates must contain only finite values")
    array.setflags(write=False)
    return array


def _readonly_annotations(
    value: Mapping[str, Any] | None,
    *,
    length: int,
    axis_name: str,
) -> Mapping[str, NDArray[Any]]:
    annotations: dict[str, NDArray[Any]] = {}
    for name, raw_values in dict(value or {}).items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{axis_name}_annotations names must be non-empty strings")
        array = np.array(raw_values, copy=True)
        if array.ndim != 1 or array.size != length:
            raise ValueError(
                f"{axis_name}_annotations[{name!r}] must have length {length}"
            )
        array.setflags(write=False)
        annotations[name] = array
    return MappingProxyType(annotations)


def _freeze_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.array(value, copy=True)
        array.setflags(write=False)
        return array
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_freeze_value(item) for item in value)
    return value


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class Panel:
    """One simulated panel and its causal decomposition.

    All matrices use the estimator-neutral ``(unit, time)`` layout. Treatment
    is binary. ``treatment_effect`` is the realized cell effect, so it is zero
    outside treated cells and ``outcome = untreated_outcome + treatment_effect``.
    The container owns read-only copies of all arrays.
    """

    outcome: FloatMatrix
    treatment: FloatMatrix
    untreated_outcome: FloatMatrix
    treatment_effect: FloatMatrix
    name: str = "panel"
    unit_ids: NDArray[Any] | None = None
    time_ids: NDArray[Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    unit_covariates: FloatMatrix | None = None
    unit_covariate_names: Sequence[str] | None = None
    effect_surface: FloatMatrix | None = None
    unit_annotations: Mapping[str, Any] = field(default_factory=dict)
    time_annotations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        outcome = _readonly_matrix(self.outcome, name="outcome")
        treatment = _readonly_matrix(self.treatment, name="treatment")
        untreated = _readonly_matrix(self.untreated_outcome, name="untreated_outcome")
        effect = _readonly_matrix(self.treatment_effect, name="treatment_effect")
        effect_surface = _readonly_matrix(
            effect if self.effect_surface is None else self.effect_surface,
            name="effect_surface",
        )
        shape = outcome.shape
        if any(
            array.shape != shape
            for array in (treatment, untreated, effect, effect_surface)
        ):
            raise ValueError("all panel matrices must have the same shape")
        if not np.all((treatment == 0.0) | (treatment == 1.0)):
            raise ValueError("treatment must contain only zero and one")
        if not np.allclose(effect[treatment == 0.0], 0.0):
            raise ValueError("treatment_effect must be zero outside treated cells")
        if not np.allclose(effect, effect_surface * treatment):
            raise ValueError(
                "treatment_effect must equal effect_surface times treatment"
            )
        if not np.allclose(outcome, untreated + effect):
            raise ValueError(
                "outcome must equal untreated_outcome plus treatment_effect"
            )

        n_units, n_periods = shape
        unit_covariates = _readonly_unit_covariates(
            self.unit_covariates, n_units=n_units
        )
        if self.unit_covariate_names is None:
            unit_covariate_names = tuple(
                f"x{index + 1}" for index in range(unit_covariates.shape[1])
            )
        else:
            unit_covariate_names = tuple(self.unit_covariate_names)
        if len(unit_covariate_names) != unit_covariates.shape[1]:
            raise ValueError("unit_covariate_names must match the unit covariate count")
        if any(not isinstance(name, str) or not name for name in unit_covariate_names):
            raise ValueError("unit_covariate_names must contain non-empty strings")
        if len(set(unit_covariate_names)) != len(unit_covariate_names):
            raise ValueError("unit_covariate_names must be unique")
        reserved = {
            "unit",
            "time",
            "outcome",
            "treatment",
            "untreated_outcome",
            "treatment_effect",
            "effect_surface",
        }
        if reserved.intersection(unit_covariate_names):
            raise ValueError("unit_covariate_names cannot use reserved panel names")
        unit_ids = (
            np.arange(n_units, dtype=np.int64)
            if self.unit_ids is None
            else self.unit_ids
        )
        time_ids = (
            np.arange(n_periods, dtype=np.int64)
            if self.time_ids is None
            else self.time_ids
        )

        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "treatment", treatment)
        object.__setattr__(self, "untreated_outcome", untreated)
        object.__setattr__(self, "treatment_effect", effect)
        object.__setattr__(self, "effect_surface", effect_surface)
        object.__setattr__(self, "unit_covariates", unit_covariates)
        object.__setattr__(self, "unit_covariate_names", unit_covariate_names)
        object.__setattr__(
            self,
            "unit_ids",
            _readonly_ids(unit_ids, length=n_units, name="unit_ids"),
        )
        object.__setattr__(
            self,
            "time_ids",
            _readonly_ids(time_ids, length=n_periods, name="time_ids"),
        )
        object.__setattr__(
            self,
            "unit_annotations",
            _readonly_annotations(
                self.unit_annotations,
                length=n_units,
                axis_name="unit",
            ),
        )
        object.__setattr__(
            self,
            "time_annotations",
            _readonly_annotations(
                self.time_annotations,
                length=n_periods,
                axis_name="time",
            ),
        )
        object.__setattr__(self, "metadata", _freeze_value(dict(self.metadata)))

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(n_units, n_periods)``."""

        return self.outcome.shape

    def summary(self) -> dict[str, Any]:
        """Return small, JSON-compatible facts about the simulated panel."""

        treated = int(self.ever_treated.sum())
        return {
            "name": self.name,
            "n_units": self.n_units,
            "n_periods": self.n_periods,
            "treated_units": treated,
            "control_units": self.n_units - treated,
            "treated_cells": int(self.treatment.sum()),
            "absorbing": self.is_absorbing,
            "true_att": self.true_att if treated else None,
            "covariates": list(self.unit_covariate_names),
        }

    def __repr__(self) -> str:
        att = f"{self.true_att:.4g}" if self.ever_treated.any() else "undefined"
        return (
            f"Panel(name={self.name!r}, shape={self.shape}, "
            f"treated_units={int(self.ever_treated.sum())}, true_att={att})"
        )

    def __reduce__(self):
        # Revalidate after unpickling so array write protection is restored.
        return (
            _restore_panel,
            ({f.name: getattr(self, f.name) for f in fields(self)},),
        )

    @property
    def n_units(self) -> int:
        """Return the number of panel units."""

        return self.shape[0]

    @property
    def n_periods(self) -> int:
        """Return the number of time periods."""

        return self.shape[1]

    @property
    def ever_treated(self) -> NDArray[np.bool_]:
        """Return a unit-level mask for units treated at least once."""

        mask = np.any(self.treatment == 1.0, axis=1)
        mask.setflags(write=False)
        return mask

    @property
    def treated_units(self) -> IntVector:
        """Return integer positions of ever-treated units."""

        positions = np.flatnonzero(self.ever_treated).astype(np.int64, copy=False)
        positions.setflags(write=False)
        return positions

    @property
    def control_units(self) -> IntVector:
        """Return integer positions of never-treated units."""

        positions = np.flatnonzero(~self.ever_treated).astype(np.int64, copy=False)
        positions.setflags(write=False)
        return positions

    @property
    def is_absorbing(self) -> bool:
        """Return whether treatment never switches off after adoption."""

        return bool(np.all(np.diff(self.treatment, axis=1) >= 0.0))

    @property
    def adoption_times(self) -> IntVector:
        """Return first-treatment positions; never-treated units use ``n_periods``."""

        if not self.is_absorbing:
            raise ValueError("adoption_times requires absorbing treatment")
        times = np.full(self.n_units, self.n_periods, dtype=np.int64)
        treated = self.ever_treated
        times[treated] = np.argmax(self.treatment[treated] == 1.0, axis=1)
        times.setflags(write=False)
        return times

    @property
    def true_att(self) -> float:
        """Return the average realized effect over treated cells."""

        treated_cells = self.treatment == 1.0
        if not np.any(treated_cells):
            raise ValueError("true_att is undefined because the panel has no treatment")
        return float(self.treatment_effect[treated_cells].mean())

    @property
    def truth(self):
        """Return dependency-free cohort and event-time truth summaries."""

        from .truth import PanelTruth

        return PanelTruth(self)

    @property
    def counterfactual_target_mask(self) -> NDArray[np.bool_]:
        """Return treated cells whose untreated outcomes are counterfactual."""

        mask = self.treatment == 1.0
        mask.setflags(write=False)
        return mask

    def to_arrays(
        self,
        fields: Sequence[str] = ("outcome", "treatment"),
        *,
        copy: bool = False,
    ) -> tuple[FloatMatrix, ...]:
        """Return outcome and treatment, or selected matrices in the given order.

        Arrays are read-only views by default. Use ``copy=True`` for estimators
        that modify their input.
        """

        allowed = {
            "outcome": self.outcome,
            "treatment": self.treatment,
            "untreated_outcome": self.untreated_outcome,
            "treatment_effect": self.treatment_effect,
            "effect_surface": self.effect_surface,
        }
        if isinstance(fields, str):
            raise TypeError("fields must be a sequence of names, such as ('outcome',)")
        unknown = set(fields).difference(allowed)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown panel fields: {names}")
        values = tuple(allowed[field] for field in fields)
        return tuple(value.copy() for value in values) if copy else values

    def to_dict(
        self,
        *,
        copy: bool = False,
        include_truth: bool = False,
        include_annotations: bool = True,
    ) -> Mapping[str, NDArray[Any]]:
        """Return one row per unit-period as a dictionary of NumPy columns.

        By default, export observed outcomes, treatment, covariates, and axis
        annotations. Set ``include_truth=True`` to also export counterfactual
        outcomes and known effects. Rows are ordered by unit, then period.
        """

        columns: dict[str, NDArray[Any]] = {
            "unit": np.repeat(self.unit_ids, self.n_periods),
            "time": np.tile(self.time_ids, self.n_units),
            "outcome": self.outcome.reshape(-1),
            "treatment": self.treatment.reshape(-1),
        }
        if include_truth:
            columns["untreated_outcome"] = self.untreated_outcome.reshape(-1)
            columns["treatment_effect"] = self.treatment_effect.reshape(-1)
            columns["effect_surface"] = self.effect_surface.reshape(-1)
        for index, name in enumerate(self.unit_covariate_names):
            columns[name] = np.repeat(self.unit_covariates[:, index], self.n_periods)
        if include_annotations:
            conflicts = set(columns).intersection(self.unit_annotations)
            conflicts.update(set(columns).intersection(self.time_annotations))
            conflicts.update(
                set(self.unit_annotations).intersection(self.time_annotations)
            )
            if conflicts:
                names = ", ".join(sorted(conflicts))
                raise ValueError(
                    f"annotation names conflict with panel columns: {names}"
                )
            for name, values in self.unit_annotations.items():
                columns[name] = np.repeat(values, self.n_periods)
            for name, values in self.time_annotations.items():
                columns[name] = np.tile(values, self.n_units)
        if copy:
            return {name: np.array(value, copy=True) for name, value in columns.items()}
        for value in columns.values():
            value.setflags(write=False)
        return MappingProxyType(columns)

    def to_pandas(
        self, *, include_truth: bool = False, include_annotations: bool = True
    ):
        """Return a pandas DataFrame with writable columns.

        Install the optional dependency with ``uv add pandas``.
        """

        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError(
                "to_pandas requires pandas; install it with `uv add pandas`"
            ) from error
        return pd.DataFrame(
            dict(
                self.to_dict(
                    copy=True,
                    include_truth=include_truth,
                    include_annotations=include_annotations,
                )
            )
        )

    def to_polars(
        self, *, include_truth: bool = False, include_annotations: bool = True
    ):
        """Return a Polars DataFrame; install with ``uv add polars``."""

        try:
            import polars as pl
        except ImportError as error:
            raise ImportError(
                "to_polars requires polars; install it with `uv add polars`"
            ) from error
        return pl.DataFrame(
            dict(
                self.to_dict(
                    include_truth=include_truth,
                    include_annotations=include_annotations,
                )
            )
        )


def _restore_panel(values: dict[str, Any]) -> Panel:
    return Panel(**values)
