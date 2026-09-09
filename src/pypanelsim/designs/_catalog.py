"""Discover and configure all built-in panel designs."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields
from difflib import get_close_matches
from typing import Any

from ..simulator import Design
from .att_dml import (
    _DESIGNS,
    ATTDMClusteredConfig,
    ATTDMConditionalConfig,
    ATTDMLatentConfig,
    att_dml,
)
from .baker import BakerConfig, baker
from .canonical import (
    CanonicalConfig,
    classic_factor,
    factor_synthetic,
    mixed_factor,
    synthetic_control,
    time_series,
    weak_factor,
)
from .ftest import (
    _COHORT_LABELS,
    _TEMPORAL_LABELS,
    FTestCohortConfig,
    FTestTemporalConfig,
    ftest_cohort,
    ftest_temporal,
)
from .gsynth import GSynthCompositeConfig, gsynth_composite
from .lepskii import _LABELS as _LEPSKII_DESIGNS
from .lepskii import LepskiiConfig, lepskii
from .regression_compression import (
    _ANSCOMBE_DESIGNS,
    AnscombeConfig,
    RegressionCompressionConfig,
    anscombe,
    regression_compression,
)


@dataclass(frozen=True)
class _Entry:
    factory: Callable[..., Design]
    config: type
    description: str
    variants: tuple[str, ...] = ()


_CATALOG = {
    "classic_factor": _Entry(
        classic_factor,
        CanonicalConfig,
        "Two latent factors with treated-control loading separation.",
    ),
    "weak_factor": _Entry(
        weak_factor,
        CanonicalConfig,
        "Ten weak factors with treated-control loading separation.",
    ),
    "synthetic_control": _Entry(
        synthetic_control,
        CanonicalConfig,
        "Sparse donor weights generate the treated counterfactual.",
    ),
    "factor_synthetic": _Entry(
        factor_synthetic,
        CanonicalConfig,
        "A mixture of latent factors and sparse donor outcomes.",
    ),
    "time_series": _Entry(
        time_series,
        CanonicalConfig,
        "Stationary or integrated autoregressive outcomes.",
    ),
    "mixed_factor": _Entry(
        mixed_factor, CanonicalConfig, "Two groups with drifting and cyclical factors."
    ),
    "baker": _Entry(
        baker, BakerConfig, "Staggered adoption with cohort-specific dynamic effects."
    ),
    "ftest_temporal": _Entry(
        ftest_temporal,
        FTestTemporalConfig,
        "One cohort with alternative event-time effect paths.",
        tuple(_TEMPORAL_LABELS),
    ),
    "ftest_cohort": _Entry(
        ftest_cohort,
        FTestCohortConfig,
        "Three cohorts with alternative effect heterogeneity.",
        tuple(_COHORT_LABELS),
    ),
    "lepskii": _Entry(
        lepskii,
        LepskiiConfig,
        "Cohort effect patterns for adaptive pooling studies.",
        tuple(_LEPSKII_DESIGNS),
    ),
    "att_dml": _Entry(
        att_dml,
        ATTDMConditionalConfig,
        "Observed or latent selection and conditional trends.",
        tuple(_DESIGNS),
    ),
    "regression_compression": _Entry(
        regression_compression,
        RegressionCompressionConfig,
        "Additive effects, unit trends, and AR(1) errors.",
    ),
    "anscombe": _Entry(
        anscombe,
        AnscombeConfig,
        "Panels with matching mean effects and different heterogeneity.",
        tuple(_ANSCOMBE_DESIGNS),
    ),
    "gsynth_composite": _Entry(
        gsynth_composite,
        GSynthCompositeConfig,
        "Weighted factor, time-series, donor, and fixed-effect outcomes.",
    ),
}


def _entry(name: str) -> _Entry:
    if name not in _CATALOG:
        matches = get_close_matches(name, _CATALOG, n=1)
        suggestion = f" Did you mean {matches[0]!r}?" if matches else ""
        raise ValueError(
            f"Unknown design {name!r}.{suggestion} "
            f"Choose from: {', '.join(available())}"
        )
    return _CATALOG[name]


def available() -> tuple[str, ...]:
    """Return all built-in family names in sorted order."""

    return tuple(sorted(_CATALOG))


def variants(name: str) -> tuple[str, ...]:
    """Return the variants of a family, or an empty tuple if it has none."""

    return _entry(name).variants


def _resolve(name: str, variant: str | None) -> tuple[_Entry, type, str | None]:
    entry = _entry(name)
    if entry.variants:
        if variant is None:
            variant = entry.variants[0]
        if variant not in entry.variants:
            raise ValueError(
                f"Unknown {name} variant {variant!r}. "
                f"Choose from: {', '.join(entry.variants)}"
            )
    elif variant is not None:
        raise ValueError(f"{name} has no variants; omit variant")
    config = entry.config
    if name == "att_dml" and variant is not None:
        if variant.startswith("latent_"):
            config = ATTDMLatentConfig
        elif variant == "clustered_arma":
            config = ATTDMClusteredConfig
    return entry, config, variant


def describe(name: str, *, variant: str | None = None) -> dict[str, Any]:
    """Return a JSON-compatible description, accepted parameters, and defaults.

    ``variant`` selects the parameter set for families such as ``att_dml``.
    The first listed variant is the default for ``create``.
    """

    entry, config_type, variant = _resolve(name, variant)
    parameters = {}
    for item in fields(config_type):
        default = item.default if item.default is not MISSING else None
        parameters[item.name] = {"type": str(item.type), "default": default}
    if name == "att_dml" and config_type is ATTDMConditionalConfig:
        # The variant selects the basis even when the config has a different flag.
        parameters["nonlinear"]["default"] = variant.endswith("_nonlinear")
    for key, parameter in inspect.signature(entry.factory).parameters.items():
        if key in {"config", "name"}:
            continue
        default = (
            None if parameter.default is inspect.Parameter.empty else parameter.default
        )
        parameters[key] = {"type": str(parameter.annotation), "default": default}
    return {
        "name": name,
        "description": entry.description,
        "variants": list(entry.variants),
        "variant": variant,
        "parameters": parameters,
    }


def create(name: str, *, variant: str | None = None, **parameters: Any) -> Design:
    """Build a design using flat keyword parameters from ``describe(name)``.

    Example: ``create('classic_factor', n_control=80, n_treated=20)``.
    Call ``.simulate(seed=42)`` on the result to draw a panel.
    """

    entry, config_type, variant = _resolve(name, variant)
    config_names = {item.name for item in fields(config_type)}
    factory_names = set(inspect.signature(entry.factory).parameters) - {
        "config",
        "name",
    }
    unknown = set(parameters) - config_names - factory_names
    if unknown:
        if "seed" in unknown or "rng" in unknown:
            raise TypeError(
                "Seeds belong to the draw: use designs.create(...).simulate(seed=42)"
            )
        raise TypeError(
            f"Unknown parameters for {name}: {', '.join(sorted(unknown))}. "
            f"Use designs.describe({name!r}, variant={variant!r}) for accepted names."
        )
    kwargs = {key: value for key, value in parameters.items() if key in factory_names}
    kwargs["config"] = config_type(
        **{key: value for key, value in parameters.items() if key in config_names}
    )
    if variant is not None:
        kwargs["name"] = variant
    return entry.factory(**kwargs)
