from dataclasses import replace
from math import erfc, sqrt

import numpy as np
import pytest

from pypanelsim import Design, assignments, outcomes
from pypanelsim.outcomes import HuberContamination


@pytest.mark.parametrize(
    ("model", "key"),
    [
        (outcomes.TwoWayFixedEffects(noise_scale=0.4), "errors"),
        (outcomes.LowRankFactors(noise_scale=0.4), "errors"),
        (outcomes.ARMA((0.5,), (0.25,), burn_in=4), "innovations"),
        (outcomes.RandomARMA(burn_in=4), "innovations"),
    ],
)
def test_paired_draws(model, key):
    design = Design(
        n_units=50,
        n_periods=12,
        outcome=model,
        assignment=assignments.RandomCohort(n_treated=8, adoption_period=7),
        effect=1.5,
    )

    def with_rate(epsilon):
        law = HuberContamination(epsilon, scale_multiplier=5)
        return design.replace(outcome=replace(model, contamination=law))

    left, right = (np.random.default_rng(42) for _ in range(2))
    base = design.simulate(rng=left)
    zero = with_rate(0).simulate(rng=right)
    np.testing.assert_array_equal(base.outcome, zero.outcome)
    assert left.random() == right.random()
    assert "contamination" not in zero.metadata["outcome"]

    clean = design.simulate(seed=23)
    noisy = with_rate(0.15).simulate(seed=23)
    np.testing.assert_array_equal(
        noisy.outcome, with_rate(0.15).simulate(seed=23).outcome
    )
    np.testing.assert_array_equal(clean.treatment, noisy.treatment)
    np.testing.assert_array_equal(clean.treatment_effect, noisy.treatment_effect)
    assert clean.true_att == noisy.true_att == 1.5
    info = noisy.metadata["outcome"]
    truth = info["contamination"]
    assert not truth["mask"].flags.writeable
    assert truth["mask"].any() and not truth["mask"].all()
    np.testing.assert_array_equal(truth["mask"], truth["shocks"] != 0)
    np.testing.assert_array_equal(
        truth["clean_innovations"], clean.metadata["outcome"][key]
    )
    np.testing.assert_array_equal(
        info[key], truth["clean_innovations"] + truth["shocks"]
    )
    if key == "errors":
        np.testing.assert_allclose(noisy.outcome - clean.outcome, truth["shocks"])
    else:
        # Recover the innovations from the paired paths after burn-in.
        delta = noisy.outcome - clean.outcome
        shocks = truth["shocks"][:, model.burn_in :]
        lhs, rhs = delta[:, 2:].copy(), shocks[:, 2:].copy()
        for lag, a in enumerate(info["ar_coefficients"], 1):
            lhs -= a * delta[:, 2 - lag : -lag]
        for lag, b in enumerate(info["ma_coefficients"], 1):
            rhs += b * shocks[:, 2 - lag : -lag]
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)


@pytest.mark.parametrize("scope", ["cell", "unit"])
def test_mixture_frequency_tail_and_covariance(scope):
    eps, k, sigma = 0.05, 6.0, 0.4
    model = outcomes.TwoWayFixedEffects(
        0, 0, sigma, contamination=HuberContamination(eps, k, scope)
    )
    panel = Design(n_units=20_000, n_periods=10, outcome=model).simulate(seed=493)
    truth = panel.metadata["outcome"]["contamination"]
    z = panel.outcome / sigma
    assert truth["mask"].mean() == pytest.approx(eps, abs=0.006)
    tail = (1 - eps) * erfc(4 / sqrt(2)) + eps * erfc(4 / (k * sqrt(2)))
    assert (np.abs(z) > 4).mean() == pytest.approx(tail, abs=0.005)
    cov = eps * (k**2 - 1) if scope == "unit" else 0
    assert (z[:, :-1] * z[:, 1:]).mean() == pytest.approx(cov, abs=0.4)
    if scope == "unit":
        assert np.all(truth["shocks"] == truth["shocks"][:, :1])


@pytest.mark.parametrize(
    "family", ["bernoulli", "beta", "poisson", "negative_binomial"]
)
def test_shocks_precede_observation_law(family):
    model = outcomes.ARMA(
        ar_coefficients=(), burn_in=0, contamination=HuberContamination(1)
    )
    linked = outcomes.LinkedOutcome(model, outcomes.ObservationLaw(family))
    panel = Design(n_units=30, n_periods=8, outcome=linked).simulate(seed=51)
    info = panel.metadata["outcome"]
    assert info["latent_model"]["contamination"]["mask"].all()
    np.testing.assert_array_equal(info["latent"], info["latent_model"]["innovations"])
    y = panel.outcome
    if family == "bernoulli":
        assert np.isin(y, [0, 1]).all()
    elif family == "beta":
        assert ((y > 0) & (y < 1)).all()
    else:
        assert ((y >= 0) & (y == np.floor(y))).all()


@pytest.mark.parametrize(
    "params",
    [{"epsilon": x} for x in [-0.01, 1.01, np.nan, True, "0.1"]]
    + [{"scale_multiplier": x} for x in [0, 1, np.inf, np.nan, True]]
    + [{"scope": "time"}],
)
def test_invalid_configuration(params):
    with pytest.raises((TypeError, ValueError)):
        replace(HuberContamination(0.1), **params)


def test_invalid_or_missing_scale():
    with pytest.raises(TypeError, match="contamination"):
        outcomes.ARMA(contamination=0.05)
    with pytest.raises(ValueError, match="positive"):
        outcomes.LowRankFactors(contamination=HuberContamination(0.05))
    with pytest.raises(ValueError, match="scale"):
        HuberContamination(1).shocks((2, 3), np.random.default_rng(7), scale=-1)
    rng = np.random.default_rng(42)
    draw = HuberContamination(0).shocks((2, 3), rng, scale=0)
    assert not draw.metadata["mask"].any() and not draw.values.any()
    assert rng.random() == np.random.default_rng(42).random()
