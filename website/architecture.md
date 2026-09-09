---
title: "How simulation works"
description: "Simulation order, component interfaces, matrix conventions, and random streams."
---

## From a design to a panel

A `Design` stores dimensions and models. Calling `design.simulate(seed=42)`
runs these steps:

1. Draw observed and latent unit features.
2. Assign treatment using those features.
3. Draw shared time features, if specified.
4. Generate untreated outcomes using the features and treatment schedule.
5. Generate treatment effects and add them to untreated outcomes.
6. Validate the result and return a `Panel` with read-only arrays.

Allowing outcomes to depend on treatment status lets a design represent
selection on untreated trends. The model makes that dependence explicit.

## Where things live

```python
from pypanelsim import Design, assignments
```

`Design` and `Panel` are the two main objects. The module names identify the
role of each model: `assignments.RandomCohort`, `outcomes.LowRankFactors`, or
`effects.Constant`. `designs` contains ready-made research designs.

The `core` module contains contexts, return types, protocols, and random-stream
tools for custom components. Most users do not need to import it.

## Custom functions

An outcome function receives `(context, rng)` and returns an untreated-outcome
matrix. The context provides `shape`, `n_units`, `n_periods`, treatment,
observed and latent unit features, and shared time features.

```python
import numpy as np


def untreated(context, rng):
    levels = rng.normal(size=(context.n_units, 1))
    return levels + rng.normal(scale=0.5, size=context.shape)


design = Design(
    n_units=100,
    n_periods=20,
    assignment=assignments.RandomCohort(25, 12),
    outcome=untreated,
    effect=1.5,
)
panel = design.simulate(seed=42)
```

An effect function receives `context` and returns a scalar, a unit vector,
a time vector, or a full matrix. When units and periods have the same count,
use `(n_units, 1)` or `(1, n_periods)` to make the axis explicit. The simulator
applies the effect only to treated cells.

## Custom classes

Use a class when a model needs its own settings or diagnostic metadata.
No inheritance is required.

| Role | Method | Return type from `core` |
|---|---|---|
| Unit features | `generate(dimensions, rng)` | `UnitFeatures` |
| Assignment | `assign(context, rng)` | `Draw` containing binary treatment |
| Time features | `generate(dimensions, rng)` | `TimeFeatures` |
| Untreated outcomes | `generate(context, rng)` | `Draw` containing $Y(0)$ |
| Treatment effects | `generate(context, rng)` | `Draw` containing realized effects |

Effect models may put the full potential-effect matrix in
`draw.metadata["effect_surface"]`. It must agree with realized effects on
treated cells. If omitted, the realized-effect matrix is used, with zero
potential effects on untreated cells.

Subclass `outcomes.Outcome` to add `+` and scalar multiplication to a custom
outcome model. Structural models can also be combined through `outcomes.Sum`.

## Matrix and time conventions

Matrices have shape `(unit, period)`. Positions are zero-based, including
adoption periods. `unit_ids` and `time_ids` are labels; changing them does not
change time positions used by models.

| Matrix | Meaning |
|---|---|
| `outcome` | observed outcome $Y$ |
| `treatment` | binary treatment $D$ |
| `untreated_outcome` | untreated potential outcome $Y(0)$ |
| `effect_surface` | potential effect $\tau$ as defined by the effect model |
| `treatment_effect` | realized effect $D \odot \tau$ |

The simulator checks finite values, matrix shapes, binary treatment, and

$$
Y = Y(0) + D \odot \tau.
$$

For absorbing treatment, `adoption_times` gives the first treated position.
Never-treated units use `n_periods`. Cohort summaries reject treatment schedules
that switch off after adoption. A panel without treatment has no defined ATT;
its printable summary reports `None`.

## Randomness and replication

`simulate(seed=42)` uses separate streams for unit features, assignment,
time features, outcomes, and effects. Adding an outcome model therefore does
not consume random draws from assignment. Reusing a seed reproduces a draw.

`replicates(n, seed=42)` yields independent panels one at a time. Reusing its
seed reproduces the sequence, and increasing `n` retains the same prefix.
Passing a NumPy `SeedSequence` does not advance the caller's object.

Use `core.RandomStreams` to set component seeds individually. Pass an explicit
`rng=numpy.random.default_rng(42)` when you want one shared stream instead.
Supply only one of `seed`, `rng`, or `streams`.

## Data ownership and processes

A panel owns read-only copies of its arrays and metadata. `to_arrays(copy=True)`
returns writable copies; `to_pandas()` also returns independent writable data.
Table exports omit counterfactuals unless `include_truth=True` is requested.

Built-in designs and panels can be pickled for multiprocessing. Standard Python
pickling requires custom functions to be defined at module level. In scripts
that start worker processes, use an `if __name__ == "__main__":` guard.
