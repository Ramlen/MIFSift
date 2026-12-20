# MIFSift

MIFSift selects features for classification from tables, event logs and arrays of past observations. It combines mutual information with model comparisons to answer two questions. Which features carry useful information? Which ones improve a model on later data?

The library includes 37 tabular selectors, window and category selection for event histories, and scikit-learn transformers. For rare binary events, the default model comparison uses Average Precision (AP). You can supply an existing model, out-of-sample scores or a Python scoring function.

[API reference](https://github.com/Ramlen/MIFSift/blob/main/docs/reference/API.md) · [Searchable HTML reference](https://github.com/Ramlen/MIFSift/blob/main/docs/reference/index.html) · [Examples](https://github.com/Ramlen/MIFSift/tree/v0.10.2/examples) · [Release notes](https://github.com/Ramlen/MIFSift/releases/tag/v0.10.2)

## Install

```bash
python -m pip install -U mifsift
```

Requires Python 3.10 or later. The base package uses NumPy, pandas, SciPy, scikit-learn and threadpoolctl. For large inputs, see [early sampling](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/LARGE.md), [streaming](https://github.com/Ramlen/MIFSift/blob/main/docs/STREAMING.md) and [connecting to S3](https://github.com/Ramlen/MIFSift/blob/main/docs/S3.md).

Use `mifsift[io]` for Parquet and S3, `mifsift[torch]` for accelerated histograms and neural selectors, `mifsift[catboost]` for CatBoost, `mifsift[viz]` for plots and HTML reports, or `mifsift[all]` for all optional integrations.

## Start with a table

Here the event rate depends on `speed`. The second feature is independent noise.

```python
import numpy as np
import pandas as pd
from mifsift import quick_select

rng = np.random.default_rng(42)
speed = rng.normal(size=6000)
data = pd.DataFrame({
    "speed": speed,
    "noise": rng.normal(size=len(speed)),
    "fraud": rng.binomial(1, np.where(speed > 1.5, 0.30, 0.005)),
})

result = quick_select(data, "fraud", top_k=1, return_report=True)
print(result.features_to_add)
print(result.audit[["baseline", "score", "gain", "decision"]])
```

For the short answer, call `quick_select(data, "fraud")`. The detailed result includes the proposed features, the decision and the gain on a separate audit period. A positive gain means an improvement. The audit evaluates the selected set as a whole.

By default, rows are chronological. For independent observations, use `chronological=False`. When starting from scratch, the default policy can return a provisional set with a warning if validation fails. Use `on_failure="reject"` or read `result.confirmed_features` for strict acceptance. With an existing baseline, additions must pass validation. Reserve a further test sample for the final estimate.

## Automatic feature discovery

Use the table from the first example. Reserve a final test period outside selection.

```python
import mifsift as ms

fs = ms.auto_select(data.iloc[:4800], "fraud", effort="medium")
print(fs.selected_features_, fs.conclusion_)
print(fs.audit_[["baseline", "score", "gain", "decision"]])
X_test = fs.transform(data.iloc[4800:].drop(columns="fraud"))
html = fs.to_html()
```

Start with `light` for MI, ANOVA and simple historical features. The default `medium` adds mRMR, Extra Trees, rules, ordered patterns and temporal paths. Choose `heavy` for a wider search including pairs, mixed windows, state models, shapelets and stochastic and Pareto set selection. Larger searches retain cheaper candidates. Performance can vary on future data.

For a scikit-learn pipeline, use `ms.AutoSelector(effort="medium")`. It preserves the original types, missing values and row index of selected input columns. Apply any required encoders and imputers downstream. Ambiguous event keys require a `schema`. Unconfirmed proposals are returned with a warning and an empty `confirmed_features_` list. The base package includes offline HTML for automatic selection. Protect exported reports and fitted estimators as they can contain category names and recent event history.

[Guide](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/AUTO.md) · [Executable pipeline](https://github.com/Ramlen/MIFSift/blob/v0.10.2/examples/automatic.py) · [Benchmark](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/BENCHMARK_0102.md)

## Streaming feature selection

Use `select_stream` for whole-file statistics. This example uses the table above. For an existing CSV, pass the path directly to `BatchSource`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import mifsift as ms

with TemporaryDirectory() as folder:
    path = Path(folder) / "train.csv"
    data.iloc[:4800].to_csv(path, index=False)
    source = ms.BatchSource(path, batch_size=1000)
    scores = ms.select_stream(
        source, "fraud", method=["mi", "anova"], top_k=1, fit_rows=2000
    )
print(scores[["method", "feature", "rank", "score", "selected"]])
print(scores.attrs["mifsift"])
```

MI and ANOVA share one scan. The initial calibration rows also contribute to the final statistics. For mRMR, supply a repeatable source and allow extra passes. [Streaming guide](https://github.com/Ramlen/MIFSift/blob/main/docs/STREAMING.md).

For an automatic tournament, `auto_select(source, "fraud")` stages fixed-width NumPy columns on local disk. Variable-width and extension columns must fit in memory. Use `transform_batches` for incremental output and [local checkpoints](https://github.com/Ramlen/MIFSift/blob/main/docs/CHECKPOINTS.md) to resume a transform.

## Read-only S3 access and authentication

Install `python -m pip install "mifsift[io]"`. With an existing AWS role or default profile, replace the example object URI and column names with your own.

```python
import mifsift as ms

source = ms.BatchSource(
    "s3://example-bucket/fraud/train.parquet",
    columns=["amount", "channel", "fraud"],
)
scores = ms.select_stream(source, "fraud", method="mi", categorical=["channel"])
```

For a named profile, create a client with `boto3.Session(profile_name="analytics-read").client("s3")` and pass it to `BatchSource` using the `client` argument. Configure a custom endpoint on the client. MIFSift reads a single object using HEAD and GET. Keep credentials out of the URI and source code. [Profiles, SSO, temporary credentials, access policies and troubleshooting](https://github.com/Ramlen/MIFSift/blob/main/docs/S3.md).

## Discover interactions and event patterns

For a binary target, learn rules with frozen thresholds, ordered event patterns and numeric intervals with two adjustable boundaries. `discover_rules` supports MI, an approximate MDL gain and one-sided Bias Scan against an out-of-sample risk estimate. The default hybrid search combines Random Intersection Trees with Monte Carlo Tree Search.

```python
import mifsift as ms

# Use the data from the first example, in chronological order.
early, later = data.iloc[:3000], data.iloc[3000:]
rules = ms.discover_rules(early, "fraud", features=["speed", "noise"],
                          method="mdl", search="hybrid", top_k=3)
print(rules.report_.head())
print(rules.to_sql())
if rules.selected_features_:
    check = ms.quick_select(later, "fraud", discovery=rules, on_failure="reject",
                            return_report=True)
    print(check.confirmed_features)
```

For an event log, fit `discover_sequences` on earlier data and use `transform(future, context=past)`. Only strictly earlier events contribute to each history. Pass fitted generators to `select`, `quick_select` or `recommend` via `discovery` on separate data. The search score describes the training sample. Keep an independent test period to measure the final gain. Search runs on CPU with a bounded rule mask cache. No new dependencies are required.

[Complete example](https://github.com/Ramlen/MIFSift/blob/v0.10.2/examples/discovery.py) · [Rule search](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/RULES.md) · [Event patterns and intervals](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/PATTERNS.md) · [Benchmarks against 0.9.1](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/BENCHMARK_0100.md)

## Select event windows and categories

This synthetic example makes risk depend on spending in the app among the last 20 payments by the same client. Each client has a separate history. The current payment and other events at its timestamp are excluded.

```python
import numpy as np
import pandas as pd
from mifsift import select_sequences

rng = np.random.default_rng(91)
n = 8000
df = pd.DataFrame({
    "client": np.arange(n) % 40,
    "at": pd.date_range("2025-01-01", periods=n, freq="min"),
    "amount": rng.exponential(100, n),
    "fee": rng.uniform(0, 3, n),
    "channel": rng.choice(["app", "pos", "atm"], n),
    "currency": rng.choice(["USD", "EUR"], n),
})
app = df.amount.where(df.channel == "app", 0.0)
past = app.groupby(df.client).transform(
    lambda x: x.shift().rolling(20, min_periods=1).sum()
)
df["fraud"] = rng.binomial(1, np.where(past > 1150, 0.28, 0.006))

report = select_sequences(
    df, "fraud", sequences=["amount", "fee"], entity="client", time="at",
    aggregations={"amount": ["sum", "max"], "fee": ["mean"]},
    segments={"channel": ["app", "atm"]},
    same_as_current=["channel", ("channel", "currency")],
    segment_aggregations={"amount": ["sum", "count", "sum_share"]},
    windows=[5, 20, "1d"], segment_window="both", method="mi",
)
print(report[["feature", "match_rate", "coverage", "score"]].head(3))
```

The leading feature in this example is `amount__sum__20__by_channel=app__global`. The report separates the fraction of windows with at least one match (`match_rate`) from the fraction yielding a finite statistic (`coverage`). An empty segment has a sum of zero.

- `segment_window="global"` filters the last N events of the client. This is the default. `"segment"` takes the last N matching events. `"both"` tests both definitions. Duration windows are computed once.
- `segments=["channel", ("channel", "currency")]` discovers up to `max_segments` frequent values per key. A fitted selector keeps these categories fixed. `same_as_current` matches the key of each new event, including previously unseen categories.
- For arrays in individual cells, omit `entity` and pass only prior observations, oldest first. Use `same_as_current={"past_channels": "channel"}` for a separate current category. Time windows require aligned timestamp arrays and the prediction time.
- `method="mi"` ranks on the data supplied. For binary targets, `method="auto"` screens by MI, compares proposals on a later period and checks one fixed set on a third period. Read `report.attrs["features_to_add"]` and `report.attrs["audit"]`. Only the first period determines the automatic category list.
- Past outcomes are excluded from ordinary aggregates. `method="transfer_entropy"` conditions on earlier outcomes with an explicit `label_available_at` column or `label_delay`. Only labels released strictly before prediction are eligible.

Use [SequenceSelector](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/reference/API.md#SequenceSelector) to rebuild the chosen columns on later events. In a long table, pass earlier observations explicitly via `transform(future, context=history)`. The same transformer supports aligned arrays without external context.

[Segment guide](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/SEGMENTS.md) · [Full event example](https://github.com/Ramlen/MIFSift/blob/v0.10.2/examples/segments.py) · [Delayed outcomes](https://github.com/Ramlen/MIFSift/blob/v0.10.2/examples/sequences.py) · [Sequence benchmark](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/BENCHMARK_090.md) · [Segment benchmark](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/BENCHMARK_091.md)

## Choose a workflow

| Goal | API |
|---|---|
| Generate and select features automatically | [`auto_select`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/AUTO.md) |
| Limit the cost of shared computations | [`recommend` with a budget](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/COST_SEARCH.md) |
| Find state transitions and subsequences | [`discover_states`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/STATES.md) |
| Compute time-aware paths and risk | [`discover_graphs`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/GRAPHS.md) |
| Get a shortlist for a binary target | [`quick_select`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/QUICK.md) |
| Rank columns by one or several methods | [`select`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/METHODS.md) |
| Compare sets against an existing prediction | [`recommend`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/RECOMMEND.md) |
| Learn features inside a scikit-learn pipeline | [`MIFSiftSelector`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/PIPELINE.md) |
| Rank aggregates from events and past observations | [`select_sequences`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/SEQUENCES.md) |

Use `conditional` to account for existing predictors. Supply independent predictions in `baseline`. The expected scale is a logit unless `baseline_kind="probability"` is set. For multiple classes, start with `select(..., method="mi")`. Include only inputs available at prediction time.

### Information and model scores

- [Mutual information](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/MULTIVARIATE_MI.md) supports seven normalization choices. The default divides the bias-corrected MI by target entropy, conditional on existing predictors when supplied. For small discrete sets, `unique_mi` scores the information lost by dropping a column. `shapley_mi` averages contributions over feature orders.
- [Joint effects](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/INTERACTIONS.md) can be missed by single-column screening. `pair_mi` searches pairs, while [`loco` and `masked_mine`](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/WIDE_MI.md) estimate contributions on held-out data using refitted models or a shared neural critic.
- [Classical selectors](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/CLASSICAL.md) include ANOVA, scikit-learn MI and Extra Trees. Other options include [mRMR](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/MRMR.md), [MINE and MINERVA](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/NEURAL.md), permutation importance and CatBoost. `raw_ap` measures how a single feature ranks observations in either direction. `ap` measures held-out predictive improvement.
- For a [custom objective](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/BUSINESS_METRICS.md), pass a Python callable in `metric` or in `final_metric` for `recommend`. The callable receives true labels, predicted probabilities and any aligned arrays from `metric_data`. Set `greater_is_better=False` to minimize a cost.

### Inference and reporting

Set `p_value=True` for tests, adjusted p-values and intervals. Filtering by adjusted p-value requires `filter_by_q=True` separately. Screening tests refer to individual scores. For overlapping histories, row-based uncertainty estimates are exploratory. [Statistical assumptions](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/INFERENCE.md)

Optional [category encoders](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/CATEGORIES.md) use training-fold information. [Plots and reports](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/VISUALIZATION.md) support PNG, SVG and standalone HTML. Category names are visible by default. Set `mask_categories=True` before sharing sensitive profiles.

`device="auto"` uses supported accelerators when available. Sorting histories, matching segments and computing aggregates run on the CPU. Device support for subsequent scoring depends on the method.

The source distribution includes the Russian user guide, method definitions, worked examples, benchmarks and tests. [Validation](https://github.com/Ramlen/MIFSift/blob/v0.10.2/docs/VALIDATION.md) · [MIT license](https://github.com/Ramlen/MIFSift/blob/v0.10.2/LICENSE)
