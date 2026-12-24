from dataclasses import replace

import numpy as np
import pytest

from pypanelsim import Design, assignments, outcomes


@pytest.mark.parametrize(
    "family", ["bernoulli", "beta", "poisson", "negative_binomial"]
)
def test_latent_and_assignment_pairing(family):
    base = outcomes.TwoWayFixedEffects() + 0.5 * outcomes.LowRankFactors(rank=2)
    design = Design(
        n_units=25,
        n_periods=12,
        outcome=base,
        assignment=assignments.RandomCohort(n_treated=5, adoption_period=7),
    )
    main = design.simulate(seed=42)
    sample = design.replace(
        outcome=outcomes.LinkedOutcome(
            base, outcomes.ObservationLaw(family=family, n_pre=7)
        )
    )
    panel = sample.simulate(seed=42)
    info = panel.metadata["outcome"]
    np.testing.assert_array_equal(panel.outcome, sample.simulate(seed=42).outcome)
    np.testing.assert_array_equal(info["latent"], main.outcome)
    np.testing.assert_array_equal(panel.treatment, main.treatment)
    assert info["center"] == pytest.approx(main.outcome[:, :7].mean())
    assert info["scale"] == pytest.approx(main.outcome[:, :7].std())
    assert not info["conditional_mean"].flags.writeable
    if family == "beta":
        assert np.all((0 < panel.outcome) & (panel.outcome < 1))
    elif family == "bernoulli":
        assert np.all(np.isin(panel.outcome, [0.0, 1.0]))
    else:
        assert np.all(panel.outcome >= 0)
        np.testing.assert_array_equal(panel.outcome, np.floor(panel.outcome))


@pytest.mark.parametrize(
    ("family", "expect", "variance"),
    [
        ("bernoulli", 0.5, 0.25),
        ("beta", 0.5, 0.25 / 31),
        ("poisson", 1.0, 1.0),
        ("negative_binomial", 1.0, 1.5),
    ],
)
def test_conditional_moments(family, expect, variance):
    law = outcomes.ObservationLaw(family)
    draw = law.draw(np.zeros((500, 500)), np.random.default_rng(280))
    np.testing.assert_allclose(draw.metadata["conditional_mean"], expect)
    assert draw.values.mean() == pytest.approx(expect, rel=0.015)
    assert draw.values.var() == pytest.approx(variance, rel=0.035)


def test_scaling_uses_only_pre_periods():
    law = outcomes.ObservationLaw("poisson", n_pre=2)
    a = np.arange(12.0).reshape(3, 4)
    b = a.copy()
    b[:, 2:] = 1000
    left, right = [law.draw(x, np.random.default_rng(88)) for x in (a, b)]
    np.testing.assert_array_equal(
        left.metadata["conditional_mean"][:, :2],
        right.metadata["conditional_mean"][:, :2],
    )
    np.testing.assert_allclose(right.metadata["conditional_mean"][:, 2:], 50.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"family": "gamma"},
        {"n_pre": 0},
        {"n_pre": True},
        {"n_pre": 2.5},
        {"slope": np.nan},
        {"intercept": np.inf},
        {"dispersion": 0},
        {"precision": -1},
        {"max_rate": 0},
    ],
)
def test_invalid_parameters(bad):
    with pytest.raises((TypeError, ValueError)):
        replace(outcomes.ObservationLaw("beta"), **bad)


@pytest.mark.parametrize(
    "latent", [np.zeros(8), np.ones((3, 4)), np.eye(2), np.full((4, 5), np.nan)]
)
def test_invalid_latent(latent):
    with pytest.raises(ValueError):
        outcomes.ObservationLaw("poisson", n_pre=3).draw(
            latent, np.random.default_rng(75)
        )


def test_negative_binomial_poisson_limit():
    law = outcomes.ObservationLaw("negative_binomial", dispersion=1e16)
    sample = law.draw(np.zeros((400, 400)), np.random.default_rng(7))
    assert sample.values.mean() == pytest.approx(1.0, abs=0.02)
    assert sample.values.var() == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("slope", [1j, np.bool_(True)])
def test_law_requires_real_parameters(slope):
    with pytest.raises(ValueError):
        outcomes.ObservationLaw("poisson", slope=slope)
