import numpy as np
import pytest

from pypanelsim import designs

SMALL = designs.CanonicalConfig(n_control=12, n_treated=4, n_pre=8, n_post=3)


@pytest.mark.parametrize(
    "generator, kwargs",
    [
        (designs.classic_factor, {"overlap": 1.0}),
        (designs.weak_factor, {"overlap": 1.0}),
        (designs.synthetic_control, {"active_share": 0.25}),
        (designs.factor_synthetic, {"overlap": 1.0}),
        (designs.time_series, {"coefficient": 0.9, "integrated": False}),
        (designs.time_series, {"coefficient": 0.2, "integrated": True}),
        (designs.mixed_factor, {"overlap": 1.0}),
    ],
)
def test_canonical_panel_contract(generator, kwargs) -> None:
    panel = generator(config=SMALL, **kwargs).simulate(seed=101)

    assert panel.shape == (16, 11)
    np.testing.assert_allclose(
        panel.outcome, panel.untreated_outcome + panel.treatment_effect
    )
    np.testing.assert_array_equal(panel.treatment[:, : SMALL.n_pre], 0.0)
    np.testing.assert_array_equal(panel.treatment[: SMALL.n_control], 0.0)
    np.testing.assert_array_equal(
        panel.treatment[SMALL.n_control :, SMALL.n_pre :], 1.0
    )
    assert panel.true_att == pytest.approx(0.4)
    assert not panel.outcome.flags.writeable


@pytest.mark.parametrize(
    "generator, kwargs",
    [
        (designs.classic_factor, {}),
        (designs.weak_factor, {}),
        (designs.synthetic_control, {}),
        (designs.factor_synthetic, {}),
        (designs.time_series, {}),
        (designs.mixed_factor, {}),
    ],
)
def test_canonical_seed_reproduces_complete_draw(generator, kwargs) -> None:
    design = generator(config=SMALL, **kwargs)
    first = design.simulate(seed=202)
    second = design.simulate(seed=202)
    third = design.simulate(seed=203)

    np.testing.assert_array_equal(first.outcome, second.outcome)
    assert not np.array_equal(first.outcome, third.outcome)


def test_registry_exposes_all_canonical_designs() -> None:
    assert set(designs.available()).issuperset(
        (
            "classic_factor",
            "factor_synthetic",
            "mixed_factor",
            "synthetic_control",
            "time_series",
            "weak_factor",
        )
    )
    panel = designs.create(
        "classic_factor", overlap=1.0, n_control=12, n_treated=4, n_pre=8, n_post=3
    ).simulate(seed=1)
    assert panel.name == "classic_factor"


def test_sparse_donor_weights_are_aligned_with_panel_units() -> None:
    panel = designs.synthetic_control(active_share=0.25, config=SMALL).simulate(
        seed=303
    )
    metadata = panel.metadata["outcome"]
    weights = metadata["donor_weights"]
    control_weights = metadata["control_donor_weights"]

    assert weights.shape == (SMALL.n_units,)
    np.testing.assert_array_equal(weights[SMALL.n_control :], 0.0)
    assert np.count_nonzero(control_weights) == 3
    np.testing.assert_allclose(control_weights.sum(), 1.0)
    np.testing.assert_allclose(
        control_weights[control_weights > 0.0], np.full(3, 1.0 / 3.0)
    )


def test_integrated_process_accumulates_stationary_increments() -> None:
    stationary = designs.time_series(
        coefficient=0.2, integrated=False, config=SMALL
    ).simulate(seed=404)
    integrated = designs.time_series(
        coefficient=0.2, integrated=True, config=SMALL
    ).simulate(seed=404)

    np.testing.assert_allclose(
        np.diff(integrated.metadata["outcome"]["process"], axis=1),
        stationary.metadata["outcome"]["process"][:, 1:],
    )


def test_weak_factors_use_r_sample_standard_deviation() -> None:
    panel = designs.weak_factor(config=SMALL).simulate(seed=405)
    factors = panel.metadata["outcome"]["factors"]
    np.testing.assert_allclose(
        factors.std(axis=1, ddof=1), np.full(10, 0.2), atol=1e-12
    )


def test_stationary_treated_mean_uses_innovation_mean() -> None:
    config = designs.CanonicalConfig(n_control=200, n_treated=200, n_pre=190, n_post=10)
    coefficient = 0.5
    panel = designs.time_series(coefficient=coefficient, config=config).simulate(
        seed=406
    )
    process = panel.metadata["outcome"]["process"]
    treated_process = process[config.n_control :, 50:]
    expected = 0.25 / (1.0 - coefficient)
    assert abs(treated_process.mean() - expected) < 0.04


def test_mixed_factor_has_two_canonical_half_panels() -> None:
    panel = designs.mixed_factor(config=SMALL).simulate(seed=407)
    metadata = panel.metadata["outcome"]
    assert metadata["first_group_controls"].size == 4
    assert metadata["second_group_controls"].size == 8
    assert metadata["first_group_factors"].shape == (2, SMALL.n_periods)
    assert metadata["second_group_factors"].shape == (2, SMALL.n_periods)


def test_config_dimensions_match_the_constructed_design() -> None:
    design = designs.classic_factor(config=SMALL)
    assert (design.n_units, design.n_periods) == (SMALL.n_units, SMALL.n_periods)


def test_invalid_canonical_arguments_fail_with_actionable_messages() -> None:
    with pytest.raises(ValueError, match="active_share"):
        designs.synthetic_control(active_share=0.0, config=SMALL).simulate()
    with pytest.raises(ValueError, match="coefficient"):
        designs.time_series(coefficient=1.0, config=SMALL).simulate()
    with pytest.raises(ValueError, match="noise_variance"):
        designs.canonical.ClassicFactorOutcome(noise_variance=-1.0)
    with pytest.raises(ValueError, match="even number"):
        designs.mixed_factor(
            config=designs.CanonicalConfig(n_control=10, n_treated=3, n_pre=8, n_post=3)
        ).simulate()
