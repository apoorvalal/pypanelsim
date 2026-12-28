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

## Binary, count and fractional outcomes

Apply an observation law to a latent outcome model. For example, this design
draws Poisson counts with a log mean that depends on the standardized latent
outcome. Only the first ten periods determine the center and scale.

```python
from pypanelsim import Design, assignments, outcomes

counts = Design(
    n_units=50,
    n_periods=16,
    assignment=assignments.RandomCohort(n_treated=10, adoption_period=10),
    outcome=outcomes.LinkedOutcome(
        outcomes.LowRankFactors(rank=2),
        outcomes.ObservationLaw("poisson", intercept=-1.0, slope=0.8, n_pre=10),
    ),
).simulate(seed=42)
```

Use `"negative_binomial"` with `dispersion` for overdispersed counts,
`"bernoulli"` for binary draws or `"beta"` with `precision` for continuous
fractions. The latter two use a logit link. The observation law generates
untreated outcomes. A nonzero additive treatment effect can move observed
outcomes outside this support.

## Rare outliers in continuous innovations

To stress-test an estimator, keep the assignment and factors fixed and widen
the noise distribution in 1% of cells.

```python
from dataclasses import replace
from pypanelsim import Design, assignments, outcomes

model = outcomes.LowRankFactors(rank=2, noise_scale=0.5)
design = Design(
    n_units=100,
    n_periods=20,
    assignment=assignments.RandomCohort(n_treated=20, adoption_period=12),
    outcome=model,
)
law = outcomes.HuberContamination(epsilon=0.01, scale_multiplier=6)
clean = design.simulate(seed=42)
noisy = design.replace(outcome=replace(model, contamination=law)).simulate(seed=42)
truth = noisy.metadata["outcome"]["contamination"]
print(truth["mask"].sum())
```

For clean noise SD $\sigma>0$ and multiplier $k>1$, each innovation follows
$(1-\epsilon)N(0,\sigma^2)+\epsilon N(0,k^2\sigma^2)$. A selected cell
keeps its clean draw and gains an independent Gaussian shock with variance
$(k^2-1)\sigma^2$. The mixture increases total variance. With `scope="unit"`,
one indicator and one signed shock persist across all dates for each unit.
The clean idiosyncratic draws still vary by date.

- `TwoWayFixedEffects` and `LowRankFactors` use `noise_scale` for level noise.
  For independent measurement noise on a continuous signal, add
  `outcomes.ARMA(ar_coefficients=(), burn_in=0, innovation_scale=0.5, contamination=law)`
  as the last component. With dynamics, shocks enter the ARMA recursion,
  including burn-in, and can affect later dates. `RandomARMA` works the same way.
- For counts, binary outcomes or fractions, put the contaminated component
  **inside** `LinkedOutcome`, before sampling. Never add it to realized links.
  Assignment precedes outcome generation. Effects are added afterward.
- `mask`, `clean_innovations` and `shocks` are simulation truth. Apply any
  observation mask separately and keep the shock labels out of model inputs.
  Custom generators can draw only the increments with
  `law.shocks((n, t), rng, scale=sigma)`.
- Omitting contamination or setting `epsilon=0` preserves draws and metadata.
  With positive rates, use `simulate(seed=...)` to pair assignment and effect
  streams. Extra draws advance the outcome stream, including later components
  and link sampling. Passing one shared `rng` also advances the effect stream.

## Matched treatment effects

Compare a time-varying effect with a constant effect that has the same ATT.
Use `ftest_temporal` for common adoption or `ftest_cohort` for staggered
adoption. The same wrapper accepts a custom effect model or a function of
the simulation context.

```python
from pypanelsim import designs, effects

base = designs.ftest_cohort("selection_on_gains")
panels = {}
for mode in ("full", "cohort", "constant"):
    effect = effects.Calibrated(base.effect, rms=0.5, mode=mode)
    panels[mode] = base.replace(effect=effect).simulate(seed=42)
```

One multiplier sets the root mean square effect to 0.5 over all treated
unit-periods. The cohort and constant comparisons then average the scaled
effects within adoption cohorts or across all treated cells. Both preserve
the ATT. The RMS can fall when effects are averaged. Use `mode="unit"` or
`mode="time"` to average within units or calendar dates.

Supply `att` to shift the mean. With both `att` and `rms`, the full path has
the requested mean and root mean square. For example, `att=0, rms=0.5`
gives a zero average effect with nonzero heterogeneity.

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
