"""End-to-end examples using only the documented public imports."""

from pypanelsim import Design, Panel, assignments, designs, outcomes


def test_custom_design_supports_short_imports_and_outcome_addition() -> None:
    design = Design(
        n_units=40,
        n_periods=12,
        assignment=assignments.RandomCohort(n_treated=10, adoption_period=8),
        outcome=outcomes.TwoWayFixedEffects() + 0.5 * outcomes.LowRankFactors(rank=2),
        effect=2.0,
    )
    panel = design.simulate(seed=42)
    assert isinstance(panel, Panel)
    assert panel.shape == (40, 12)
    assert panel.true_att == 2.0


def test_default_design_can_simulate_an_untreated_panel() -> None:
    panel = Design(n_units=10, n_periods=5).simulate(seed=1)
    assert panel.summary()["true_att"] is None
    assert panel.control_units.size == 10


def test_designs_namespace_covers_all_public_families() -> None:
    canonical = designs.classic_factor().simulate(seed=42)
    baker = designs.baker().simulate(seed=42)
    lepskii = designs.lepskii(
        "complete_homogeneity", config=designs.LepskiiConfig(n_units=120)
    ).simulate(seed=42)

    assert canonical.name == "classic_factor"
    assert baker.name == "baker_event_study"
    assert lepskii.name == "lepskii_complete_homogeneity"
