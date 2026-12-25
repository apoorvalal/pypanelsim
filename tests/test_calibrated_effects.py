from dataclasses import replace

import numpy as np
import pytest

from pypanelsim import Design, assignments, designs, effects
from pypanelsim.core import Draw

MIXED = Design(
    n_units=6,
    n_periods=7,
    assignment=assignments.FixedAdoption({0: 1, 1: 1, 2: 3, 3: 5, 4: 5}),
)


def _values(context):
    i, t = np.indices(context.treatment.shape)
    return (2 * i - 1) * (t + 2)


@pytest.mark.parametrize("family", ["ftest_temporal", "ftest_cohort"])
@pytest.mark.parametrize("rms", [0.1, 0.5])
def test_all_ftest_effects_on_unequal_exposure_lengths(family, rms):
    for name in designs.variants(family):
        if family == "ftest_temporal":
            config = designs.FTestTemporalConfig(
                n_units=20, n_periods=30, adoption_period=20
            )
            base = designs.ftest_temporal(name, config=config)
        else:
            base = designs.ftest_cohort(
                name, config=designs.FTestCohortConfig(n_units=20)
            )
        original = base.simulate(seed=16)
        w = original.treatment.astype(bool)
        raw = original.treatment_effect[w]
        expected = raw * rms / np.sqrt(np.mean(raw**2))
        cal = effects.Calibrated(base.effect, rms=rms)
        for mode in ("full", "constant", "cohort"):
            panel = base.replace(effect=replace(cal, mode=mode)).simulate(seed=16)
            np.testing.assert_array_equal(panel.treatment, w)
            np.testing.assert_array_equal(
                panel.untreated_outcome, original.untreated_outcome
            )
            np.testing.assert_allclose(
                panel.metadata["effect"]["full_surface"][w], expected, atol=1e-14
            )
            np.testing.assert_array_equal(panel.treatment_effect[~w], 0.0)
            assert panel.true_att == pytest.approx(expected.mean(), abs=1e-14)
            if mode == "full":
                np.testing.assert_allclose(
                    panel.treatment_effect[w], expected, atol=1e-14
                )


@pytest.mark.parametrize("mode", ["full", "constant", "cohort", "unit", "time"])
def test_projections_have_the_same_att(mode):
    effect = effects.Calibrated(_values, rms=0.5, att=-0.2, mode=mode)
    panel = MIXED.replace(effect=effect).simulate(seed=17)
    w = panel.treatment.astype(bool)
    full = panel.metadata["effect"]["full_surface"]
    assert not full.flags.writeable
    assert np.sqrt(np.mean(full[w] ** 2)) == pytest.approx(0.5)
    assert panel.true_att == pytest.approx(-0.2)
    units, dates = np.where(w)
    labels = {
        "cohort": w.argmax(axis=1)[units],
        "unit": units,
        "time": dates,
        "constant": np.ones(len(units)),
        "full": np.arange(len(units)),
    }[mode]
    for label in np.unique(labels):
        np.testing.assert_allclose(
            panel.treatment_effect[w][labels == label],
            full[w][labels == label].mean(),
            atol=1e-14,
        )
    np.testing.assert_allclose(
        panel.outcome, panel.untreated_outcome + panel.effect_surface * w
    )


def test_stochastic_effect_is_drawn_once_and_matched_across_modes():
    effect = effects.RandomUnit(mean=0.5, scale=1.0)
    a = MIXED.replace(effect=effects.Calibrated(effect, att=0.0)).simulate(seed=31)
    b = MIXED.replace(
        effect=effects.Calibrated(effect, att=0.0, mode="constant")
    ).simulate(seed=31)
    c = MIXED.replace(effect=effect).simulate(seed=31)
    np.testing.assert_allclose(
        a.treatment_effect, c.treatment_effect - c.true_att * c.treatment
    )
    np.testing.assert_array_equal(
        a.effect_surface, b.metadata["effect"]["full_surface"]
    )
    np.testing.assert_allclose(b.treatment_effect, 0.0, atol=1e-14)


def test_signed_scalars_and_boundary_targets():
    for raw, kwargs, att in [
        (-2.0, dict(rms=0.3), -0.3),
        (0.1, dict(att=0.2, rms=0.2), 0.2),
        (0.0, dict(rms=0.0), 0.0),
        (-0.1, dict(att=0.0), 0.0),
    ]:
        panel = MIXED.replace(effect=effects.Calibrated(raw, **kwargs)).simulate(
            seed=41
        )
        np.testing.assert_allclose(panel.treatment_effect, att * panel.treatment)


@pytest.mark.parametrize(
    "options",
    [
        dict(rms=np.inf),
        dict(rms=-0.1),
        dict(rms=True),
        dict(att=np.nan),
        dict(att=-1.0, rms=0.2),
        dict(mode="bad"),
    ],
)
def test_invalid_targets(options):
    with pytest.raises(ValueError):
        effects.Calibrated(1.0, **options)


def test_no_support_and_impossible_targets():
    with pytest.raises(ValueError, match="treated cell"):
        Design(n_units=2, n_periods=6, effect=effects.Calibrated(1.0)).simulate(seed=9)
    for const, kwargs in [(0.0, dict(rms=1.0)), (0.1, dict(att=0.2, rms=0.3))]:
        with pytest.raises(ValueError, match="variation"):
            MIXED.replace(effect=effects.Calibrated(const, **kwargs)).simulate(seed=42)


def test_invalid_wrapped_effect_is_rejected():
    class BadEffect:
        def generate(self, context, rng):
            return Draw(np.ones_like(context.treatment))

    with pytest.raises(ValueError, match="invalid effect"):
        MIXED.replace(effect=effects.Calibrated(BadEffect(), rms=1.0)).simulate(seed=3)
    with pytest.raises(TypeError):
        effects.Calibrated("not an effect")


def test_nearly_constant_path_preserves_both_targets():
    path = effects.CohortEventTime({1: (1.0, np.nextafter(1.0, 2.0))})
    panel = Design(
        n_units=2,
        n_periods=3,
        assignment=assignments.FixedAdoption({0: 1}),
        effect=effects.Calibrated(path, rms=0.5, att=0.0),
    ).simulate(seed=2)
    np.testing.assert_allclose(panel.treatment_effect[0], [0.0, -0.5, 0.5])
    assert panel.true_att == 0.0
