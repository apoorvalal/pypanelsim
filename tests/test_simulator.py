import numpy as np
import pytest

from pypanelsim import Design
from pypanelsim.assignments import FixedCohort, Logit, RandomCohort
from pypanelsim.core import Dimensions, Draw, resolve_rng
from pypanelsim.effects import CallableEffect, Constant
from pypanelsim.features import GaussianTime, GaussianUnits
from pypanelsim.outcomes import CallableOutcomeModel


def gaussian_outcome(context, rng):
    values = rng.normal(size=(context.dimensions.n_units, context.dimensions.n_periods))
    return Draw(values, {"distribution": "normal"})


def make_simulator() -> Design:
    return Design(
        name="gaussian",
        n_units=8,
        n_periods=6,
        assignment=FixedCohort(n_treated=2, adoption_period=4),
        outcome=CallableOutcomeModel(gaussian_outcome),
        effect=Constant(1.5),
    )


def test_composed_simulator_is_seeded_and_estimator_neutral() -> None:
    simulator = make_simulator()
    first = simulator.simulate(seed=91)
    second = simulator.simulate(seed=91)
    third = simulator.simulate(seed=92)

    np.testing.assert_array_equal(first.outcome, second.outcome)
    assert not np.array_equal(first.outcome, third.outcome)
    assert first.metadata["assignment"]["model"] == "FixedCohort"
    assert first.metadata["outcome"]["distribution"] == "normal"
    assert first.true_att == 1.5

    class MeanDifferenceEstimator:
        def fit(self, outcome, treatment):
            self.value = float(outcome[treatment == 1].mean())
            return self

    estimator = MeanDifferenceEstimator().fit(*first.to_arrays())
    assert np.isfinite(estimator.value)


def test_iter_simulations_spawns_reproducible_independent_streams() -> None:
    simulator = make_simulator()
    first = list(simulator.replicates(3, seed=101))
    second = list(simulator.replicates(3, seed=101))

    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.outcome, right.outcome)
    assert not np.array_equal(first[0].outcome, first[1].outcome)


def test_resolve_rng_rejects_ambiguous_inputs() -> None:
    with pytest.raises(ValueError, match="seed or rng"):
        resolve_rng(seed=1, rng=np.random.default_rng(1))
    with pytest.raises(TypeError, match="Generator"):
        resolve_rng(rng="not a generator")


def test_simulator_validates_component_shape_and_effect_support() -> None:
    dimensions = Dimensions(4, 5)

    def wrong_shape(context, rng):
        del context, rng
        return np.zeros((2, 2))

    simulator = Design(
        name="bad_shape",
        n_units=dimensions.n_units,
        n_periods=dimensions.n_periods,
        assignment=FixedCohort(1, 3),
        outcome=CallableOutcomeModel(wrong_shape),
        effect=Constant(),
    )
    with pytest.raises(ValueError, match="untreated outcome must have shape"):
        simulator.simulate(seed=1)


def test_feature_model_is_shared_by_assignment_outcome_and_dataset() -> None:
    dimensions = Dimensions(20, 6)

    def feature_outcome(context, rng):
        noise = rng.normal(scale=0.01, size=(dimensions.n_units, dimensions.n_periods))
        signal = context.observables[:, :1] + 2.0 * context.unobservables[:, :1]
        return Draw(signal + noise, {"shared_features": True})

    simulator = Design(
        name="feature_selection",
        n_units=dimensions.n_units,
        n_periods=dimensions.n_periods,
        assignment=Logit(
            adoption_period=4,
            intercept=-0.5,
            observable_coefficients=(1.0,),
            unobservable_coefficients=(1.0,),
        ),
        outcome=CallableOutcomeModel(feature_outcome),
        effect=Constant(1.0),
        features=GaussianUnits(n_observables=1, n_unobservables=1),
    )
    panel = simulator.simulate(seed=12)

    np.testing.assert_allclose(
        panel.unit_covariates,
        panel.metadata["assignment"]["linear_predictor"][:, None]
        + 0.5
        - panel.metadata["features"]["unobservables"],
    )
    assert panel.unit_covariate_names == ("x1",)
    assert panel.metadata["outcome"]["shared_features"] is True


def test_simulator_accepts_unit_effect_lambda() -> None:
    dimensions = Dimensions(8, 6)
    simulator = Design(
        name="heterogeneous_effects",
        n_units=dimensions.n_units,
        n_periods=dimensions.n_periods,
        assignment=FixedCohort(n_treated=3, adoption_period=4),
        outcome=CallableOutcomeModel(gaussian_outcome),
        effect=lambda x: 1.0 + 0.5 * x.observables[:, 0] + 0.75 * x.unobservables[:, 0],
        features=GaussianUnits(n_observables=1, n_unobservables=1),
    )
    panel = simulator.simulate(seed=14)

    assert isinstance(simulator.effect, CallableEffect)
    expected = (
        1.0
        + 0.5 * panel.unit_covariates[:, 0]
        + 0.75 * panel.metadata["features"]["unobservables"][:, 0]
    )
    np.testing.assert_allclose(panel.metadata["effect"]["unit_effects"], expected)
    np.testing.assert_allclose(
        panel.treatment_effect,
        expected[:, None] * panel.treatment,
    )


def test_simulator_shares_time_features_with_outcome_and_effect() -> None:
    dimensions = Dimensions(8, 6)

    def time_feature_outcome(context, rng):
        noise = rng.normal(scale=0.01, size=(dimensions.n_units, dimensions.n_periods))
        return context.time_features[:, 0][None, :] + noise

    simulator = Design(
        name="unit_time_heterogeneity",
        n_units=dimensions.n_units,
        n_periods=dimensions.n_periods,
        assignment=FixedCohort(n_treated=3, adoption_period=3),
        outcome=CallableOutcomeModel(time_feature_outcome),
        effect=lambda x: (
            (1.0 + 0.5 * x.observables[:, 0])[:, None]
            * (1.0 + 0.25 * x.time_features[:, 0])[None, :]
        ),
        features=GaussianUnits(n_observables=1, n_unobservables=0),
        time_features=GaussianTime(n_features=1),
    )
    panel = simulator.simulate(seed=15)

    time_features = panel.metadata["time_features"]["values"]
    expected_surface = (1.0 + 0.5 * panel.unit_covariates[:, 0])[:, None] * (
        1.0 + 0.25 * time_features[:, 0]
    )[None, :]
    np.testing.assert_allclose(
        panel.metadata["effect"]["effect_surface"], expected_surface
    )
    np.testing.assert_allclose(
        panel.treatment_effect, expected_surface * panel.treatment
    )
    assert panel.metadata["effect"]["normalization"] == "surface"
    assert panel.metadata["time_features"]["feature_names"] == ("v1",)


def test_time_features_do_not_perturb_assignment_stream() -> None:
    dimensions = Dimensions(20, 8)
    common = {
        "n_units": dimensions.n_units,
        "n_periods": dimensions.n_periods,
        "assignment": RandomCohort(6, 5),
        "outcome": CallableOutcomeModel(gaussian_outcome),
        "effect": Constant(),
        "features": GaussianUnits(1, 1),
    }
    without_time = Design(name="without_time", **common).simulate(seed=21)
    with_time = Design(
        name="with_time",
        time_features=GaussianTime(2),
        **common,
    ).simulate(seed=21)

    np.testing.assert_array_equal(without_time.treatment, with_time.treatment)
