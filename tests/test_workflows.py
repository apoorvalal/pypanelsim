"""Research workflows and failure cases for the simplified API."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from pypanelsim import Design, assignments, core, designs, effects, features, outcomes


def make_design():
    return Design(
        n_units=40,
        n_periods=12,
        assignment=assignments.RandomCohort(10, 8),
        outcome=outcomes.TwoWayFixedEffects(noise_scale=0.5),
        effect=effects.RandomUnit(mean=1.5, scale=0.2),
    )


def test_default_seed_streams_isolate_unrelated_component_changes():
    design = make_design()
    base = design.simulate(seed=54)
    changed = design.replace(
        features=features.GaussianUnits(3, 4),
        outcome=outcomes.TwoWayFixedEffects() + outcomes.LowRankFactors(),
    ).simulate(seed=54)
    np.testing.assert_array_equal(base.treatment, changed.treatment)
    np.testing.assert_array_equal(base.effect_surface, changed.effect_surface)


def test_replicates_do_not_mutate_seed_sequences_and_keep_prefixes():
    sequence = np.random.SeedSequence(77)
    before = sequence.state.copy()
    design = make_design()
    first = list(design.replicates(2, seed=sequence))
    second = list(design.replicates(3, seed=sequence))
    assert sequence.state == before
    for left, right in zip(first, second[:2], strict=True):
        np.testing.assert_array_equal(left.outcome, right.outcome)
    assert not np.array_equal(first[0].outcome, first[1].outcome)
    one = design.simulate(seed=sequence)
    two = design.simulate(seed=sequence)
    np.testing.assert_array_equal(one.outcome, two.outcome)


def test_panel_exports_observations_by_default_and_truth_only_on_request():
    panel = make_design().simulate(seed=1)
    observed = panel.to_dict()
    assert {
        "outcome",
        "treatment",
        "ever_treated",
        "adoption_period",
    } <= observed.keys()
    assert {"untreated_outcome", "treatment_effect", "effect_surface"}.isdisjoint(
        observed
    )
    assert {"untreated_outcome", "treatment_effect", "effect_surface"} <= panel.to_dict(
        include_truth=True
    ).keys()
    assert len(repr(panel)) < 150
    assert len(repr(make_design())) < 250
    assert "array(" not in repr(panel)
    json.dumps(panel.summary(), allow_nan=False)


def test_pandas_and_polars_exports_have_expected_rows_and_values():
    pytest.importorskip("pandas")
    panel = make_design().simulate(seed=1)
    frame = panel.to_pandas()
    assert frame.shape[0] == panel.n_units * panel.n_periods
    assert "untreated_outcome" not in frame
    frame.loc[0, "outcome"] = 1e9
    assert panel.outcome[0, 0] != 1e9
    pytest.importorskip("polars")
    polars_frame = panel.to_polars(include_truth=True)
    np.testing.assert_allclose(
        polars_frame["outcome"].to_numpy(), panel.outcome.ravel()
    )
    assert "untreated_outcome" in polars_frame.columns


def test_design_and_panel_can_travel_through_a_spawned_process():
    design = designs.ftest_cohort(
        "homogeneous", config=designs.FTestCohortConfig(n_units=60)
    )
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        panel = pool.submit(design.simulate, seed=14).result(timeout=30)
    np.testing.assert_array_equal(panel.outcome, design.simulate(seed=14).outcome)
    assert not panel.outcome.flags.writeable


@pytest.mark.parametrize("value", [1.5, True, "20"])
def test_fractional_boolean_and_string_counts_fail_early(value):
    with pytest.raises(TypeError, match="n_units must be an integer"):
        Design(n_units=value, n_periods=12)
    with pytest.raises(TypeError, match="n_treated must be an integer"):
        assignments.RandomCohort(value, 8)
    with pytest.raises(TypeError, match="rank must be an integer"):
        outcomes.LowRankFactors(rank=value)
    with pytest.raises(TypeError, match="n_control must be an integer"):
        designs.CanonicalConfig(n_control=value)


def test_invalid_models_and_replication_counts_fail_with_useful_messages():
    with pytest.raises(TypeError, match="assignment"):
        Design(n_units=10, n_periods=5, assignment=object())
    with pytest.raises(TypeError, match="outcome"):
        Design(n_units=10, n_periods=5, outcome=object())
    with pytest.raises(TypeError, match="n must be an integer"):
        list(make_design().replicates(1.5))


@pytest.mark.parametrize("value", [1.5, True, "2"])
def test_positions_and_cohort_sizes_are_not_silently_converted(value):
    constructors = (
        lambda: assignments.FixedCohort(1, 3, treated_units=[value]),
        lambda: assignments.FixedAdoption({value: 3}),
        lambda: assignments.FixedAdoption({1: value}),
        lambda: assignments.RandomCohort(1, 3, eligible_units=[value]),
        lambda: assignments.RandomStaggered([value], [2]),
        lambda: assignments.RandomStaggered([3], [value]),
        lambda: assignments.MultinomialLogit([value]),
        lambda: effects.CohortEventTime({value: [1, 1]}),
        lambda: designs.BakerConfig(adoption_years=(value, 1998, 2007)),
        lambda: designs.BakerConfig(cohort_state_counts=(value, 18, 15)),
        lambda: designs.FTestCohortConfig(adoption_periods=(value, 20, 30)),
        lambda: designs.LepskiiConfig(adoption_periods=(value,)),
    )
    for construct in constructors:
        with pytest.raises(TypeError, match="must be an integer"):
            construct()


def test_fixed_cohort_owns_the_supplied_positions():
    positions = [0, 2]
    assignment = assignments.FixedCohort(2, 3, treated_units=positions)
    positions[0] = 9
    assert assignment.treated_units == (0, 2)


def test_square_panels_require_an_explicit_axis_for_vector_effects():
    context = core.SimulationContext(core.Dimensions(3, 3), np.ones((3, 3)))
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="ambiguous"):
        effects.CallableEffect(lambda _: np.arange(3)).generate(context, rng)
    draw = effects.CallableEffect(lambda _: np.arange(3)[:, None]).generate(
        context, rng
    )
    np.testing.assert_array_equal(draw.values[:, 0], np.arange(3))
