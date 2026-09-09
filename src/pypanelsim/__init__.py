"""Synthetic panel data for causal inference and estimator comparisons."""

from . import assignments, designs, effects, features, outcomes, profiles
from .data import Panel
from .simulator import Design

__version__ = "0.2.0"

__all__ = [
    "Design",
    "Panel",
    "assignments",
    "designs",
    "effects",
    "features",
    "outcomes",
    "profiles",
]
