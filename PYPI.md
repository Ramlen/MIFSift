# MIFSift

MIFSift selects features for classification from tables, event logs and arrays of past observations. It combines mutual information with model comparisons to answer two questions. Which features carry useful information? Which ones improve a model on later data?

The library includes 39 tabular selectors, feature generation from ordinary columns and event histories, and scikit-learn transformers. For rare binary events, the default model comparison uses Average Precision (AP). You can supply an existing model, out-of-sample scores or a Python scoring function.

**[Documentation](https://ramlen.github.io/MIFSift/)** · [API reference](https://ramlen.github.io/MIFSift/api/) · [Methods](https://ramlen.github.io/MIFSift/methods/) · [Examples and notebook](https://ramlen.github.io/MIFSift/examples/) · [Release notes](https://github.com/Ramlen/MIFSift/releases)

## New in 0.10.10

- [OperatingPolicy](https://ramlen.github.io/MIFSift/guides/decisions/) lets `auto_select` and `AutoSelector` compare shortlisted sets under empirical FPR and recall constraints. Default AP selection is unchanged.
- [Cost-aware decisions](https://ramlen.github.io/MIFSift/guides/costs/). Calibrate a tied-score threshold with `optimize_cutoff` and check it on subsequent outcomes with `decision_cost`. Price misses, false positives and reviews per observation.
- [Drift monitoring](https://ramlen.github.io/MIFSift/guides/monitor/). Compare a frozen cutoff with a rolling alternative and the attainable recall on mature labels. See the [paired benchmarks](https://ramlen.github.io/MIFSift/guides/benchmark-01010/) for gains and failures under drift.

## Threshold updates and stability

- [Adaptive thresholds](https://ramlen.github.io/MIFSift/guides/adaptive/) with `adaptive_cutoff`. Update a frozen model's decision threshold using only mature historical negatives. Replay a schedule and inspect both false positive rate and recall, including delayed outcomes. This is opt-in. A shifting score distribution can still breach a target FPR.
- [Generator tournaments](https://ramlen.github.io/MIFSift/guides/families/) reuse fitted predictions and delete-block scores with bounded memory. In `heavy`, comparisons on sparse validation blocks now check the stability of switches between qualified proposals.
- [Paired benchmarks against 0.10.8](https://ramlen.github.io/MIFSift/guides/benchmark-0109/) include timing, peak memory, AP and output width.

## Feature selection and model audits

- [Generator tournaments](https://ramlen.github.io/MIFSift/guides/families/) compare raw fields, generated families and combinations on the same chronological validation blocks. Inspect `family_tournament_` for paired gains and selection decisions. Set `family_tournament="report"` for diagnostics or `"off"` for the 0.10.7 selection policy.
- [Information loss](https://ramlen.github.io/MIFSift/guides/certificate/) uses a logarithmic lower bound on the oracle Brier gap when you explicitly confirm independent audit conditions. Use `bound="hoeffding"` to reproduce the previous bound.
- [Low-FPR calibration](https://ramlen.github.io/MIFSift/guides/fpr/) supports a confidence level under stationary independent negative scores. Track a frozen threshold on later blocks with `audit_cutoff`, including delayed labels. Distribution shift can invalidate the calibration guarantee.

## Event data and feature reports

- [Event time and embeddings](https://github.com/Ramlen/MIFSift/blob/main/docs/ADVANCED.md). Use `as_of_split` for shared chronological splits with label delays, `TemporalFeatures` for visible gaps, `VectorSpec` and `EmbeddingFeatures` for explicit vector spaces, and `HistoricalNeighbors` for frozen reference banks. The [example](https://github.com/Ramlen/MIFSift/blob/main/examples/time_audit.py) runs on synthetic data without downloads.
- [Evidence and uncertainty](https://github.com/Ramlen/MIFSift/blob/main/docs/EVIDENCE.md). Specify class priors with `prior_information`, randomize whole events with `event_tests`, or evaluate an oracle Brier gap lower bound with `information_loss` under explicit sampling assumptions. Compare achievable low-FPR operating points with a separately calibrated and audited threshold.
- [Interactive feature cards](https://github.com/Ramlen/MIFSift/blob/main/docs/REVIEW.md). Inspect class histograms, WoE and IV, blockwise MI, AP and PSI, dependencies and optional external contribution intervals. Run `python -m mifsift data.csv --target fraud --output report.html` on a local CSV. The automatic HTML report works with the base installation.

## Install

```bash
python -m pip install -U mifsift
```

Requires Python 3.10 or later. The base package uses NumPy, pandas, SciPy, scikit-learn and threadpoolctl. For large inputs, see [early sampling](https://github.com/Ramlen/MIFSift/blob/main/docs/LARGE.md), [streaming](https://ramlen.github.io/MIFSift/guides/streaming/) and [connecting to S3](https://ramlen.github.io/MIFSift/guides/s3/).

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
print(fs.generation_plan_)
print(fs.passport_[["feature", "selected", "frequency", "status", "nearest", "loco"]])
print(fs.required_features_)
print(fs.funnel_)
print(fs.generated_cleaning_[["feature", "reason", "representative"]].head())
print(fs.audit_[["baseline", "score", "gain", "decision"]])
X_test = fs.transform(data.iloc[4800:].drop(columns="fraud"))
html = fs.to_html()
```

Since 0.10.5, `generation="auto"` screens individual fields and pairs on earlier data to decide when to try formulas and rules. History and graph features are evaluated separately. Inspect `generation_plan_` for decisions, `signal_report_` for the early evidence, `selection_checks_` for comparisons with smaller sets and `validation_blocks_` for scores over time. Use `generation="always"` to explore all eligible families within the effort budget or `generation="off"` to select only raw columns.

Three cleaning stages check raw inputs, compare each generator's shortlist against existing candidates, then refit a model to test removals from the winning set. Inspect `funnel_` for counts and `generated_cleaning_` for group representatives and reasons.

Since 0.10.6, `review="auto"` checks signal across time blocks, compares against shuffled labels and refits models after dropping groups of features. Use `review="report"` for diagnostics without revising the proposal or `"off"` to skip these checks. Inspect `passport_` for sources, distributions and contributions, and `family_loco_` for each comparison. [Reading the report](https://ramlen.github.io/MIFSift/guides/review/) · [Temporal drift experiments](https://ramlen.github.io/MIFSift/guides/drift-0106/)

For stricter pipelines, `on_unconfirmed="raise"` stops fitting if the proposal is empty or fails the final audit. The audit compares the whole set to a constant predictor. Individual features may still be noise. Validate the complete pipeline on later data. See the [noise and interaction controls](https://ramlen.github.io/MIFSift/guides/noise-0106/).

Shadow estimates are exploratory. For binary outcomes and independent observations with a known multivariate Gaussian predictor distribution, [`gaussian_knockoffs`](https://ramlen.github.io/MIFSift/api/gaussian_knockoffs/) provides a separate model-X knockoff+ filter. Supplying sample moments or screening on the outcome first can invalidate false discovery rate control.

Start with `light` for MI, ANOVA, simple formulas and historical features. The default `medium` adds mRMR, Extra Trees, rules, ordered patterns and temporal paths. Choose `heavy` for a wider search including pairs, mixed windows, state models, shapelets and stochastic and Pareto set selection. Larger searches retain cheaper candidates. Performance can vary on future data.

With event timestamps, `medium` and `heavy` can use distances to earlier observations of each class. For delayed outcomes set `schema={"time": "timestamp", "label_available_at": "known_at"}`. Both observation and label must precede the snapshot boundary. Without an event clock automatic selection skips class geometry. Protect fitted models because they can store class-specific reference points.

All three efforts check the tournament winner for redundant columns before the final audit. Read `redundancy_` for decisions and validation losses. To inspect your own shortlist, use [`dependence_report` and `prune_redundancy`](https://github.com/Ramlen/MIFSift/blob/main/docs/REDUNDANCY.md). The first compares predictors without labels. The second refits a model with and without each proposed removal. You can protect existing columns and prioritize information, stability, cost, model contribution or centrality in a group.

For a scikit-learn pipeline, use `ms.AutoSelector(effort="medium")`. It preserves the original types, missing values and row index of selected input columns. Apply any required encoders and imputers downstream. Ambiguous event keys require a `schema`. Unconfirmed proposals are returned with a warning and an empty `confirmed_features_` list. The base package includes offline HTML for automatic selection. Protect exported reports and fitted estimators as they can contain category names and recent event history.

[Guide](https://github.com/Ramlen/MIFSift/blob/main/docs/AUTO.md) · [Executable pipeline](https://github.com/Ramlen/MIFSift/blob/main/examples/automatic.py) · [Benchmark](https://github.com/Ramlen/MIFSift/blob/main/docs/BENCHMARK_0108.md) · [Large tables](https://github.com/Ramlen/MIFSift/blob/main/docs/SCALE_0106.md)

## Clean, generate and compare features

```python
train = data.iloc[:4800]
clean, reasons = ms.clean_features(train, features=["speed", "noise"], return_report=True)
gen = ms.FeatureGenerator(features=["speed", "noise"], effort="medium", top_k=5)
Z_train = gen.fit_transform(clean, "fraud")
Z_test = gen.transform(data.iloc[4800:].drop(columns="fraud"))
print(gen.report_[["sources", "formula", "score", "selected"]])
partial = ms.select(train, "fraud", features=["noise"],
                    conditional=["speed"], method="partial_pearson")
```

[Cleaning](https://ramlen.github.io/MIFSift/guides/cleaning/) identifies empty, constant and exactly matching columns. [Tabular generation](https://ramlen.github.io/MIFSift/guides/tabular/) covers products, ratios, signed transforms and category-specific values. Set `tabular=False` to disable extended input cleaning, row-wise formulas and class geometry. Other generators still participate in shared screening and final validation.

For distances to earlier examples of each class, use `FeatureGenerator(feature_set="all", time="event_time", label_available_at="known_at")` with your timestamp columns. Training uses `fit_transform` with strictly earlier blocks and released labels. Future transforms require times strictly after training. See the [executable example](https://github.com/Ramlen/MIFSift/blob/main/examples/tabular.py).

Use `partial_pearson` or `partial_spearman` to compare residuals after controlling for background features. Both work with `select` for binary targets and with `dependence_report` or `prune_redundancy` for predictor pairs.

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

MI and ANOVA share one scan. The initial calibration rows also contribute to the final statistics. For mRMR, supply a repeatable source and allow extra passes. [Streaming guide](https://ramlen.github.io/MIFSift/guides/streaming/).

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

For a named profile, create a client with `boto3.Session(profile_name="analytics-read").client("s3")` and pass it to `BatchSource` using the `client` argument. Configure a custom endpoint on the client. MIFSift reads a single object using HEAD and GET. Keep credentials out of the URI and source code. [Profiles, SSO, temporary credentials, access policies and troubleshooting](https://ramlen.github.io/MIFSift/guides/s3/).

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

[Complete example](https://github.com/Ramlen/MIFSift/blob/main/examples/discovery.py) · [Rule search](https://github.com/Ramlen/MIFSift/blob/main/docs/RULES.md) · [Event patterns and intervals](https://github.com/Ramlen/MIFSift/blob/main/docs/PATTERNS.md) · [Benchmarks against 0.9.1](https://github.com/Ramlen/MIFSift/blob/main/docs/BENCHMARK_0100.md)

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

Use [SequenceSelector](https://github.com/Ramlen/MIFSift/blob/main/docs/reference/API.md#SequenceSelector) to rebuild the chosen columns on later events. In a long table, pass earlier observations explicitly via `transform(future, context=history)`. The same transformer supports aligned arrays without external context.

[Segment guide](https://github.com/Ramlen/MIFSift/blob/main/docs/SEGMENTS.md) · [Full event example](https://github.com/Ramlen/MIFSift/blob/main/examples/segments.py) · [Delayed outcomes](https://github.com/Ramlen/MIFSift/blob/main/examples/sequences.py) · [Sequence benchmark](https://github.com/Ramlen/MIFSift/blob/main/docs/BENCHMARK_090.md) · [Segment benchmark](https://github.com/Ramlen/MIFSift/blob/main/docs/BENCHMARK_091.md)

## Choose a workflow

| Goal | API |
|---|---|
| Generate and select features automatically | [`auto_select`](https://github.com/Ramlen/MIFSift/blob/main/docs/AUTO.md) |
| Limit the cost of shared computations | [`recommend` with a budget](https://github.com/Ramlen/MIFSift/blob/main/docs/COST_SEARCH.md) |
| Find state transitions and subsequences | [`discover_states`](https://github.com/Ramlen/MIFSift/blob/main/docs/STATES.md) |
| Compute time-aware paths and risk | [`discover_graphs`](https://github.com/Ramlen/MIFSift/blob/main/docs/GRAPHS.md) |
| Get a shortlist for a binary target | [`quick_select`](https://github.com/Ramlen/MIFSift/blob/main/docs/QUICK.md) |
| Rank columns by one or several methods | [`select`](https://github.com/Ramlen/MIFSift/blob/main/docs/METHODS.md) |
| Compare sets against an existing prediction | [`recommend`](https://github.com/Ramlen/MIFSift/blob/main/docs/RECOMMEND.md) |
| Learn features inside a scikit-learn pipeline | [`MIFSiftSelector`](https://github.com/Ramlen/MIFSift/blob/main/docs/PIPELINE.md) |
| Rank aggregates from events and past observations | [`select_sequences`](https://github.com/Ramlen/MIFSift/blob/main/docs/SEQUENCES.md) |

Use `conditional` to account for existing predictors. Supply independent predictions in `baseline`. The expected scale is a logit unless `baseline_kind="probability"` is set. For multiple classes, start with `select(..., method="mi")`. Include only inputs available at prediction time.

### Information and model scores

- [Mutual information](https://github.com/Ramlen/MIFSift/blob/main/docs/MULTIVARIATE_MI.md) supports seven normalization choices. The default divides the bias-corrected MI by target entropy, conditional on existing predictors when supplied. For small discrete sets, `unique_mi` scores the information lost by dropping a column. `shapley_mi` averages contributions over feature orders.
- [Joint effects](https://github.com/Ramlen/MIFSift/blob/main/docs/INTERACTIONS.md) can be missed by single-column screening. `pair_mi` searches pairs, while [`loco` and `masked_mine`](https://github.com/Ramlen/MIFSift/blob/main/docs/WIDE_MI.md) estimate contributions on held-out data using refitted models or a shared neural critic.
- [Classical selectors](https://github.com/Ramlen/MIFSift/blob/main/docs/CLASSICAL.md) include ANOVA, scikit-learn MI and Extra Trees. Other options include [mRMR](https://github.com/Ramlen/MIFSift/blob/main/docs/MRMR.md), [MINE and MINERVA](https://github.com/Ramlen/MIFSift/blob/main/docs/NEURAL.md), permutation importance and CatBoost. `raw_ap` measures how a single feature ranks observations in either direction. `ap` measures held-out predictive improvement.
- For a [custom objective](https://github.com/Ramlen/MIFSift/blob/main/docs/BUSINESS_METRICS.md), pass a Python callable in `metric` or in `final_metric` for `recommend`. The callable receives true labels, predicted probabilities and any aligned arrays from `metric_data`. Set `greater_is_better=False` to minimize a cost.

### Inference and reporting

Set `p_value=True` for tests, adjusted p-values and intervals. Filtering by adjusted p-value requires `filter_by_q=True` separately. Screening tests refer to individual scores. For overlapping histories, row-based uncertainty estimates are exploratory. [Statistical assumptions](https://github.com/Ramlen/MIFSift/blob/main/docs/INFERENCE.md)

Optional [category encoders](https://github.com/Ramlen/MIFSift/blob/main/docs/CATEGORIES.md) use training-fold information. [Plots and reports](https://github.com/Ramlen/MIFSift/blob/main/docs/VISUALIZATION.md) support PNG, SVG and standalone HTML. Category names are visible by default. Set `mask_categories=True` before sharing sensitive profiles.

`device="auto"` uses supported accelerators when available. Sorting histories, matching segments and computing aggregates run on the CPU. Device support for subsequent scoring depends on the method.

The source distribution includes the Russian user guide, method definitions, worked examples, benchmarks and tests. [Validation](https://github.com/Ramlen/MIFSift/blob/main/docs/VALIDATION.md) · [MIT license](https://github.com/Ramlen/MIFSift/blob/main/LICENSE)
