# pypanelsim

Generate synthetic panel data with known treatment effects. Choose a research
design or combine assignment, outcome, and effect models. Fit your own estimator
to the result and compare its estimates with the effects used to generate it.

Python 3.10+; NumPy is the only required dependency.

```bash
uv add "pypanelsim @ git+https://github.com/apoorvalal/pypanelsim.git"
```

## Start with a preset

```python
from pypanelsim import designs

design = designs.classic_factor(overlap=1.0)
panel = design.simulate(seed=42)
print(panel)
print(panel.true_att)
```

Every preset returns a reusable `Design`. Every `simulate` call returns a
`Panel`. Seeds belong to the draw.

## Build a design

```python
from pypanelsim import Design, assignments, effects, outcomes

design = Design(
    n_units=200,
    n_periods=40,
    assignment=assignments.RandomCohort(n_treated=80, adoption_period=25),
    outcome=(
        outcomes.TwoWayFixedEffects(noise_scale=0.5)
        + 0.7 * outcomes.LowRankFactors(rank=2)
    ),
    effect=effects.LinearRamp(slope=0.2),
)
panel = design.simulate(seed=42)

# Change one assumption and reuse the same component seeds.
constant_effect = design.replace(effect=2.0).simulate(seed=42)
```

`assignments`, `outcomes`, `effects`, and `features` contain the models for each
part of a simulation. `core` contains the types needed to write custom components.
Plain outcome functions accept `(context, rng)`; plain effect functions accept
`context`. A scalar effect is also accepted.

## Use the result

```python
outcome, treatment = panel.to_arrays()
columns = panel.to_dict()

# Optional: uv add pandas
frame = panel.to_pandas()
event_effects = panel.truth.event_study()
```

Matrices have shape `(n_units, n_periods)` and are read-only. Use
`to_arrays(copy=True)` for an estimator that changes its inputs. Data-frame
exports contain observed data by default. Request `include_truth=True` to add
counterfactual outcomes and known effects. `to_polars()` is also available when
Polars is installed.

Each panel stores `outcome`, `treatment`, `untreated_outcome`, `effect_surface`,
and `treatment_effect`, with

$$
Y_{it} = Y_{it}(0) + D_{it}\tau_{it}.
$$

`panel.summary()` returns a small JSON-compatible dictionary. Printing a panel
shows its dimensions, treated-unit count, and true ATT.

## Find and configure designs

```python
designs.available()  # all 14 families
designs.variants("lepskii")  # effect patterns within a family
designs.describe("classic_factor")  # parameter names, types, and defaults

small = designs.create(
    "classic_factor",
    n_control=80,
    n_treated=20,
    n_pre=20,
    n_post=10,
)
```

Use `create` for flat parameters or machine-generated specifications. Named
factories also accept typed configuration objects, such as
`designs.classic_factor(config=designs.CanonicalConfig(n_control=80))`.

| Family | Purpose |
|---|---|
| `classic_factor`, `weak_factor`, `mixed_factor` | latent-factor benchmarks |
| `synthetic_control`, `factor_synthetic`, `time_series` | donor and time-series benchmarks |
| `baker` | TWFE with cohort-specific dynamic effects |
| `ftest_temporal`, `ftest_cohort` | event-study heterogeneity |
| `lepskii` | adaptive pooling across cohorts |
| `att_dml` | conditional and latent trends |
| `regression_compression`, `anscombe` | large panels and effect heterogeneity |
| `gsynth_composite` | a composite stress test |

The command line provides the same discovery in JSON:

```bash
uv run python -m pypanelsim list
uv run python -m pypanelsim describe att_dml --variant latent_parallel
uv run python -m pypanelsim sample classic_factor --seed 42
```

## Repeat an experiment

```python
for replication, panel in enumerate(design.replicates(100, seed=42)):
    outcome, treatment = panel.to_arrays()
    # Fit an estimator and record a statistic here.
```

Replications are generated one at a time. Reusing a seed repeats the sequence;
increasing its length keeps the earlier draws unchanged. Feature, assignment,
time-feature, outcome, and effect models use separate random streams by default.
Pass `rng=numpy.random.default_rng(...)` to intentionally share one stream.

Built-in designs and panels support Python multiprocessing. Custom functions
must be defined at module level to work with Python's standard pickle support.

## Documentation and development

The [documentation](https://apoorvalal.github.io/pypanelsim/) includes executable
tutorials, figures, and applications with PyFixest and crabbymetrics. Agents can
start with [llms.txt](https://apoorvalal.github.io/pypanelsim/llms.txt).

```bash
git clone https://github.com/apoorvalal/pypanelsim.git
cd pypanelsim
uv sync --extra docs --extra estimators --extra polars
uv run pytest
uv run ruff check .
QUARTO_PYTHON="$PWD/.venv/bin/python" uv run quarto render website --execute -M freeze:false --execute-daemon 0
uv run python scripts/check_docs.py
uv build
```

This is a research project. Version 0.2 changes the public API and seeded draws;
pin a commit for a reproducible study. Estimators and experiment runners belong
in the analysis that uses the library.

MIT license.
