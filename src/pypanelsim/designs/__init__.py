"""Configured benchmark families with stable, descriptive constructors."""

from .att_dml import (
    ATTDMClusteredConfig,
    ATTDMConditionalConfig,
    ATTDMLatentConfig,
    att_dml,
    available_att_dml_designs,
)
from .baker import BakerConfig, baker
from .canonical import (
    CanonicalConfig,
    available_canonical_designs,
    classic_factor,
    factor_synthetic,
    make_canonical,
    mixed_factor,
    synthetic_control,
    time_series,
    weak_factor,
)
from .ftest import (
    FTestCohortConfig,
    FTestTemporalConfig,
    available_ftest_cohort_designs,
    available_ftest_temporal_designs,
    ftest_cohort,
    ftest_cohort_profiles,
    ftest_temporal,
    ftest_temporal_profile,
)
from .gsynth import GSynthCompositeConfig, gsynth_composite
from .lepskii import LepskiiConfig, available_lepskii_designs, lepskii, lepskii_profiles
from .regression_compression import (
    AnscombeConfig,
    RegressionCompressionConfig,
    anscombe,
    available_anscombe_designs,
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
    "available_anscombe_designs",
    "available_att_dml_designs",
    "available_canonical_designs",
    "available_ftest_cohort_designs",
    "available_ftest_temporal_designs",
    "available_lepskii_designs",
    "baker",
    "classic_factor",
    "factor_synthetic",
    "ftest_cohort",
    "ftest_cohort_profiles",
    "ftest_temporal",
    "ftest_temporal_profile",
    "gsynth_composite",
    "lepskii",
    "lepskii_profiles",
    "make_canonical",
    "mixed_factor",
    "regression_compression",
    "synthetic_control",
    "time_series",
    "weak_factor",
]
