"""Configured benchmark families with stable, descriptive constructors."""

from .att_dml import (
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
    FTestCohortConfig,
    FTestTemporalConfig,
    ftest_cohort,
    ftest_cohort_profiles,
    ftest_temporal,
    ftest_temporal_profile,
)
from .gsynth import GSynthCompositeConfig, gsynth_composite
from .lepskii import LepskiiConfig, lepskii, lepskii_profiles
from .regression_compression import (
    AnscombeConfig,
    RegressionCompressionConfig,
    anscombe,
    regression_compression,
)

__all__ = [
    "ATTDMClusteredConfig",
    "ATTDMConditionalConfig",
    "ATTDMLatentConfig",
    "AnscombeConfig",
    "BakerConfig",
    "CanonicalConfig",
    "FTestCohortConfig",
    "FTestTemporalConfig",
    "GSynthCompositeConfig",
    "LepskiiConfig",
    "RegressionCompressionConfig",
    "anscombe",
    "att_dml",
    "available",
    "baker",
    "classic_factor",
    "create",
    "describe",
    "factor_synthetic",
    "ftest_cohort",
    "ftest_cohort_profiles",
    "ftest_temporal",
    "ftest_temporal_profile",
    "gsynth_composite",
    "lepskii",
    "lepskii_profiles",
    "mixed_factor",
    "regression_compression",
    "synthetic_control",
    "time_series",
    "variants",
    "weak_factor",
]

from ._catalog import available, create, describe, variants
