import numpy as np

from pypanelsim import Design
from pypanelsim.assignments import RandomCohort
from pypanelsim.core import (
    Dimensions,
    RandomStreams,
    SimulationContext,
)
from pypanelsim.effects import Constant
from pypanelsim.features import (
    CorrelatedGaussian,
    GaussianUnits,
    att_dml_nonlinear_basis,
)
from pypanelsim.outcomes import (
    ARMA,
    CallableOutcomeModel,
    ClusteredTrend,
    LowRankFactors,
    RandomARMA,
    TwoWayFixedEffects,
    UnitPosition,
    UnitTrend,
)


def test_correlated_features_keep_raw_estimator_covariates() -> None:
    dimensions = Dimensions(4000, 2)
    draw = CorrelatedGaussian(
        n_features=6,
        correlation=0.5,
        transform=att_dml_nonlinear_basis,
        estimator_uses_raw=True,
    ).generate(dimensions, np.random.default_rng(4))

    assert draw.observables.shape == (4000, 9)
    assert draw.estimator_observables.shape == (4000, 6)
    correlation = np.corrcoef(draw.estimator_observables[:, :2], rowvar=False)[0, 1]
    assert abs(correlation - 0.5) < 0.05


def test_two_way_fixed_effects_and_rank_k_factor_expose_components() -> None:
    dimensions = Dimensions(30, 20)
    context = SimulationContext(dimensions, np.zeros((30, 20)))
    twfe = TwoWayFixedEffects(1.0, 0.5, 0.0).generate(context, np.random.default_rng(5))
    factor = LowRankFactors(rank=3, noise_scale=0.0).generate(
        context, np.random.default_rng(6)
    )

    assert twfe.metadata["kind"] == "two_way_fixed_effects"
    assert np.linalg.matrix_rank(twfe.values) <= 2
    assert factor.metadata["loadings"].shape == (30, 3)
    assert factor.metadata["factors"].shape == (20, 3)
    assert np.linalg.matrix_rank(factor.values) == 3


def test_arma_unit_trend_and_cluster_trend_have_panel_shape() -> None:
    dimensions = Dimensions(20, 30)
    context = SimulationContext(dimensions, np.zeros((20, 30)))
    models = (
        ARMA((0.4,), (0.2,), burn_in=20),
        RandomARMA(2, 2, burn_in=20),
        UnitTrend(0.5),
        UnitPosition(0.0, 2.0, 0.5),
        ClusteredTrend(4, 0.5),
    )
    for model in models:
        draw = model.generate(context, np.random.default_rng(7))
        assert draw.values.shape == (20, 30)
        assert np.all(np.isfinite(draw.values))


def test_named_streams_isolate_assignment_from_unrelated_feature_draws() -> None:
    dimensions = Dimensions(50, 8)
    common = {
        "n_units": dimensions.n_units,
        "n_periods": dimensions.n_periods,
        "assignment": RandomCohort(15, 5),
        "outcome": CallableOutcomeModel(lambda context, rng: rng.normal(size=(50, 8))),
        "effect": Constant(),
    }
    without_features = Design(name="plain", **common)
    with_features = Design(name="features", features=GaussianUnits(3, 2), **common)

    first = without_features.simulate(streams=RandomStreams.from_seed(11))
    second = with_features.simulate(streams=RandomStreams.from_seed(11))
    np.testing.assert_array_equal(first.treatment, second.treatment)
    assert set(second.unit_annotations) >= {"ever_treated", "adoption_period"}
