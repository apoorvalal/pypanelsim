"""Public discovery must describe parameters that actually build each design."""

import json
import pickle
import subprocess
import sys

import numpy as np
import pytest

from pypanelsim import Design, designs

CASES = [
    (name, variant)
    for name in designs.available()
    for variant in (designs.variants(name) or (None,))
]


@pytest.mark.parametrize("name,variant", CASES)
def test_every_catalog_entry_describes_builds_and_survives_pickle(name, variant):
    description = json.loads(
        json.dumps(designs.describe(name, variant=variant), allow_nan=False)
    )
    parameters = {
        key: value["default"] for key, value in description["parameters"].items()
    }
    design = designs.create(name, variant=variant, **parameters)
    assert isinstance(design, Design)
    restored = pickle.loads(pickle.dumps(design))
    first = design.simulate(seed=83)
    second = restored.simulate(seed=83)
    np.testing.assert_array_equal(first.outcome, second.outcome)
    panel = pickle.loads(pickle.dumps(first))
    np.testing.assert_array_equal(panel.treatment, first.treatment)
    assert not panel.outcome.flags.writeable
    assert (
        not panel.metadata["effect"]["effect_surface"].flags.writeable
        if "effect_surface" in panel.metadata["effect"]
        else True
    )


def test_flat_configuration_and_typed_factory_agree():
    flat = designs.create(
        "classic_factor", n_control=12, n_treated=4, n_pre=8, n_post=3, overlap=1.0
    )
    typed = designs.classic_factor(
        overlap=1.0,
        config=designs.CanonicalConfig(n_control=12, n_treated=4, n_pre=8, n_post=3),
    )
    np.testing.assert_array_equal(
        flat.simulate(seed=12).outcome, typed.simulate(seed=12).outcome
    )


def test_discovery_errors_suggest_the_next_action():
    with pytest.raises(ValueError, match="Did you mean 'classic_factor'"):
        designs.create("clasic_factor")
    with pytest.raises(ValueError, match="no variants"):
        designs.create("classic_factor", variant="constant")
    with pytest.raises(ValueError, match="Choose from"):
        designs.create("lepskii", variant="missing")
    with pytest.raises(TypeError, match=r"designs\.describe"):
        designs.create("lepskii", misspelled_units=20)
    with pytest.raises(TypeError, match="simulate"):
        designs.create("classic_factor", seed=42)


def test_variant_selects_the_correct_configuration_fields():
    conditional = designs.describe("att_dml", variant="conditional_parallel_trends")
    latent = designs.describe("att_dml", variant="latent_parallel")
    assert "n_features" in conditional["parameters"]
    assert "n_features" not in latent["parameters"]
    assert "n_periods" in latent["parameters"]


def test_command_line_outputs_machine_readable_results():
    command = [sys.executable, "-m", "pypanelsim"]
    listing = subprocess.run(
        [*command, "list"], check=True, capture_output=True, text=True
    )
    assert {row["name"] for row in json.loads(listing.stdout)} == set(
        designs.available()
    )
    sample = subprocess.run(
        [
            *command,
            "sample",
            "classic_factor",
            "--seed",
            "12",
            "--parameters",
            '{"n_control": 12, "n_treated": 4, "n_pre": 8, "n_post": 3}',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(sample.stdout)
    assert summary["n_units"] == 16
    assert summary["n_periods"] == 11
    invalid = subprocess.run(
        [*command, "sample", "classic_factor", "--parameters", "[]"],
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2
    assert "JSON object" in invalid.stderr
