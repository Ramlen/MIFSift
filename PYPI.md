# MIFSift

MIFSift ranks candidate features for classification and measures how much they
add to a baseline. It supports numeric and categorical columns, missing values,
rare events, frozen binary scores and fitted classifiers. The input must fit in memory.

[User guide](https://github.com/Ramlen/MIFSift#readme) · [API reference](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/reference/API.md) · [Segment benchmark](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/BENCHMARK_091.md) · [Examples](https://github.com/Ramlen/MIFSift/tree/v0.9.1/examples)

## Install

```bash
python -m pip install mifsift
python -m pip install "mifsift[all]"
```

The base package uses NumPy, pandas, SciPy, scikit-learn and threadpoolctl.
Install the optional `torch` extra for GPU histograms, MINE and MINERVA, or the
`catboost` extra for CatBoost. Install `mifsift[viz]` for Matplotlib figures and standalone HTML. The `all` extra includes all three. Use a PyTorch build
compatible with your accelerator.

## Aggregate events by category in 0.9.1

Combine several numeric fields with category filters in a single event stream.
Use a fixed list of channels, discover frequent keys during training or match
the current event's channel and currency.

```python
from mifsift import select_sequences

report = select_sequences(
    df, "fraud", sequences=["amount", "fee"], entity="client", time="at",
    aggregations={"amount": ["sum", "max"], "fee": ["mean"]},
    segments={"channel": ["app", "atm"]},
    same_as_current=["channel", ("channel", "currency")],
    segment_aggregations={"amount": ["sum", "count", "sum_share"]},
    windows=[5, 20, "1d"], segment_window="both", top_k=4,
)
print(report.attrs["features_to_add"])
```

The default `segment_window="global"` filters the last N events of each client.
Use `"segment"` for the last N matching events or `"both"` to search both.
For automatic discovery, set `segments=["channel"]`. A fitted `SequenceSelector`
reuses the same chosen categories when transforming new data.

[Segment guide](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/SEGMENTS.md) ·
[Runnable example](https://github.com/Ramlen/MIFSift/blob/v0.9.1/examples/segments.py)

## Select features from numeric histories in 0.9.0

Rank aggregates and choose window sizes for numeric arrays or event tables.
By default, arrays contain previous observations from oldest to newest.

```python
from mifsift import select_sequences

report = select_sequences(
    df, "fraud", sequences="past_amounts", current="amount",
    time="at", conditional=["old_score"], top_k=4,
)
print(report.attrs["features_to_add"])
print(report.attrs["audit"])
```

For one row per event, use `sequences="amount", entity="client", time="at"`.
Only strictly earlier events of the same entity enter a history. Set `current=True`
to compare the current value with that history. Fit a `SequenceSelector` and call
`transform(future, context=history)` to apply the selected recipes.

For binary targets, the default search uses a mutual information screen, comparison on a later
period and a final check on a third period. The default metric is Average Precision.
Use `method="mi"` for direct ranking. Add `feature_set="all"` to try fixed
convolution filters alongside the default interpretable features.

Only `method="transfer_entropy"` conditions on previous outcomes. Specify
`label_available_at` or `label_delay` so only outcomes known strictly before
the prediction can enter the conditioning set. With overlapping histories,
row-based p-values and intervals are exploratory.

See the [guide](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/SEQUENCES.md)
and [runnable example](https://github.com/Ramlen/MIFSift/blob/v0.9.1/examples/sequences.py).

## Held-out contributions for wide data in 0.8.3

With `method="loco"`, fit a joint classifier and refit without each input.
The default score measures the decrease in held-out log loss, in nats.
Use `Config(loco_model="tree")` for a cheaper probe or `metric="ap"`
for the change in Average Precision. A Python scoring function also works.

With `method="masked_mine"`, train a single PyTorch critic per fold on
complete and partially hidden inputs. Score each feature by the held-out
drop in the critic objective divided by target entropy. Both selectors
are opt-in. Their estimates depend on the fitted models and may be negative.

See the [guide](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/WIDE_MI.md),
[example](https://github.com/Ramlen/MIFSift/blob/v0.9.1/examples/wide_mi.py)
and [comparison on 57 to 1,558 features](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/BENCHMARK_083.md).

## Vector mutual information in 0.8.2

For small, discrete candidate sets, `unique_mi` measures the information lost
when dropping a column. `shapley_mi` averages contributions over feature
orders and can share credit between redundant inputs. The report includes
`joint_mi` for the whole candidate vector given the protected inputs.
Both methods use observed discrete states on the CPU. High singleton rates
make empirical joint information unreliable.

```python
import numpy as np
from mifsift import Config, select

a, b, c = np.tile(np.indices((2, 2, 2)).reshape(3, -1), 200)
report = select(
    np.column_stack([a, b, c]), a ^ b ^ c,
    method=["mi", "pair_mi", "unique_mi", "shapley_mi"],
    config=Config(bins=2, mi_normalization="target", mi_report_all=True),
)
print(report[["method", "feature", "score", "score_feature", "joint_mi"]])
```

The default scale remains target entropy. Discrete MI scores also support
`feature`, `geometric`, `arithmetic`, `min`, `max` and `none` (nats).
Chance correction is a separate setting. See the [guide](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/MULTIVARIATE_MI.md)
and [comparison with 0.8.1](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/BENCHMARK_082.md).

## Custom business metrics in 0.8.1

Pass a Python function to `select(metric=...)`, `quick_select(metric=...)` or
`recommend(final_metric=...)`. For binary targets the function receives 0/1
labels and event probabilities. It must return one finite number. For example,
to minimize missed fraud value plus the cost of each review, define a function
and pass a column of transaction amounts through `metric_data`.

```python
from mifsift import quick_select

def cost(y_true, y_score, *, amount):
    review = y_score >= 0.10
    return (5 * review + amount * y_true * ~review).mean()

# df must include candidate features, fraud labels and transaction amounts.
# result = quick_select(df, "fraud", metric=cost, greater_is_better=False,
#                       metric_data={"amount": "amount_rub"}, return_report=True)
```

MIFSift aligns the additional data with validation rows and bootstrap samples.
A column referenced by name is excluded from automatic feature discovery.
Positive gain always indicates improvement. See the [complete examples](https://github.com/Ramlen/MIFSift/blob/v0.9.1/examples/business_metrics.py) and [metric reference](https://github.com/Ramlen/MIFSift/blob/v0.9.1/docs/reference/API.md#custom_metrics).

## Compare features

```python
import numpy as np
import pandas as pd
from scipy.special import expit
from mifsift import quick_select, recommend, select

rng = np.random.default_rng(42)
n = 20_000
base = -4.5 + rng.normal(size=n)
speed = rng.normal(size=n)
df = pd.DataFrame({
    "base": base,
    "speed": speed,
    "channel": rng.choice(["web", "app", None], size=n),
    "noise": rng.normal(size=n),
    "event": rng.binomial(1, expit(base + 1.4 * speed - 1)),
})
# Rows are already in chronological order.
print(quick_select(df, "event"))
options = dict(conditional=["base"], baseline="base", method=["mi", "raw_ap", "ap"])
report = select(df, "event", **options)
print(report[["method", "feature", "score", "rank", "combined_rank"]])

result = recommend(df, "event", **options, final_model="boost", top_k=2)
print(result.selected_features)
print(result.overview)
print(result.audit)
```

- `quick_select(df, "event")` returns up to five features for a binary target.
  The default `strategy="auto"` compares up to seven proposals, including ANOVA,
  Extra Trees and sklearn mutual information. The last two use a stratified
  sample of up to 8192 screening rows by default. Use `classic_max_rows=None`
  to remove this limit. Specify `budget` from 1 to 7 to restrict the pool.
  Use `strategy="tournament"` for the 0.7 pool or `strategy="search"` for 0.6.
  It assumes chronological row order, screens up to 200,000 rows across three
  disjoint samples, and checks for stable Average Precision gains. Set
  `chronological=False` for independent rows. Pass `return_report=True` to see
  `features_to_add`, the proposal before the final check in `selected_features`
  and the reason in `audit.quick_reason`. An empty list is a valid outcome.
  Remove any columns unavailable at prediction time before calling the function.
- When starting from scratch, `quick_select` and `recommend` can return a
  provisional list with `UnconfirmedSelectionWarning` after a failed audit.
  Set `on_failure="reject"` or read `confirmed_features` for strict acceptance.
  Additions to an existing baseline always require a positive validation result.
- `select` returns a pandas table with per-method ranks. Multiple selectors also
  produce a family-balanced rank. Direct metrics such as `raw_ap` evaluate both
  feature directions. The predictive selector `ap` measures held-out improvement.
- `recommend` is a binary classification workflow. It screens on one sample,
  compares proposals and checks removals on a second sample, then measures
  the locked set on a third sample. Average Precision is the default objective.
  The search is heuristic. Noise may be selected on finite samples. The audit can
  show a loss, even for the winning set. Set `stability=1.0` for more conservative
  pruning based on variability across validation blocks.
- `recommend(df, "event", strategy="tournament")` compares selectors on
  expanding histories, refits on all pre-audit rows and checks the chosen set
  once. Recent tuning windows receive higher weights. Use `time_windows=1`
  for a single tuning period. Sort observations chronologically before calling.
- Use `elimination=True` to drop weaker selectors between tournament windows.
  Use `strategy="conditional_tournament"` with `conditional` or `baseline` to
  choose the size and composition of a proposed addition. A failed check
  always retains the baseline.
- Use `MIFSiftSelector(method="mi", top_k=5)` as the first step of a
  scikit-learn Pipeline so feature selection is repeated inside each training fold.
- `method="ks"` compares class distributions on an ordered feature.
  `method="pair_mi"` searches for joint information beyond marginal signals.
  `method="permutation"` evaluates a fitted boosting model after shuffling
  all encoded columns of a feature together on each validation fold.
- MINERVA supports optional interval penalties and `Config(project_gates=True)`
  for a hard limit on candidate weights. The previous ratio penalty remains the default.
- The library includes `sklearn_mi`, `anova` and `extra_trees`. Normalized mRMR
  is the default in 0.6. Use `Config(mrmr_variant="mid")` for the earlier rule.
- Set `p_value=True` to request tests and confidence intervals. The separate
  `filter_by_q=True` option filters screening results using per-method adjusted
  p-values. Screening inference does not cover the adaptive subset search.
- Pass `split=(screen, tune, audit)` with three disjoint arrays of row positions for
  temporal evaluation. Inner `cv` indices refer to the screening sample.
  Supply only out-of-sample baseline scores or a model trained independently.
- `device="auto"` uses supported accelerators visible to each backend. Limit CUDA
  with a request such as `device="cuda:0,2"` or force CPU with `device="cpu"`.
  Some stages, including scikit-learn models and statistical inference, run on the CPU.

## Categories and plots

Use `Config(cat_encoding="auto")` with `tree` or `boost` to compare encoders
inside each training fold. By default in this mode the input must be in time
order. Training statistics exclude the current and future labels. Use
`cat_order="random"` for independent rows. The default `Config()` preserves
the original sklearn encodings. Statistical selectors `chi2`, `g_test` and
`hellinger` use discrete contingency tables, including a separate missing level.

With the visualization extra installed, `visualize(result, df, "event")` builds
feature profiles from discovery rows only. Call `view.to_html("report.html")`
on the returned view, or `view.save("profile.svg", "profile", feature="speed")`.
Category values are visible by default. Pass `mask_categories=True` to replace
them with labels before sharing.

The source distribution contains the Russian user guide, method definitions,
statistical assumptions, worked examples and tests. Python 3.10+ · MIT.
