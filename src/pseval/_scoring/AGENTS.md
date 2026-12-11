# Scoring Guide

Scoring computes the `Score` of each forecast, stores scores, and summarizes them. It never samples a model.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | The public `Score`, and `Scorer`: every family's metrics and one split's traces, which pairs a batch of forecasts with their observed suffixes and returns their `Score`s. |
| `score.py` | `score`: a generations file scored and written as a scores file, with progress. |
| `workers.py` | `Workers`: the spawned processes that score blocks of a generations file, each with its own CUDA memory share, and the default worker count. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and the public `ScoresReader`. |
| `summary.py` | `Summary` and `Summary.of`: the equal-weight mean of every metric over a set of `Score`s. |

## Contracts

- Scoring composes and the metrics compute: `Scorer` builds each `ForecastPair` from a forecast and its case's trace, and never names a metric's state, such as the vocabulary, the Declare model, or the signature kernel. It reaches the metrics only through `build_families`, `FamilyMetrics.values`, and `metric_names`.
- Forecasts are trusted: they were checked by `forecast_batches` when sampled, so scoring checks them again nowhere.
- `Scorer` scores in its caller's process and knows nothing of workers. It keeps only each case's activities and inter-event minutes, so `Workers` sends one light copy to each process.
- The scores file mirrors the generations file: one row per prefix, the `_artifact.PREFIX_FIELDS` columns then one float64 column per metric, in `metric_names()` order, and one block per generations block, written as soon as it is scored, in file order. Its `Provenance` names the model, the task, and the generations file.
- A score holds no observed data, such as the observed suffix length: a breakdown by it reads the task.
