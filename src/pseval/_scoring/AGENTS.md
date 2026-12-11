# Scoring Guide

Scoring computes the `Score` of each forecast, stores scores, and summarizes them. It never samples a model.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | The public `Score`, and `Scorer`: the metrics' state and one split's traces, which joins a batch of forecasts with their observed suffixes and returns their `Score`s. |
| `score.py` | `score`: a generations file scored and written as a scores file, with progress. |
| `workers.py` | `Workers`: the spawned processes that score the batches of forecasts they are sent, a bounded number in flight, each with its own CUDA memory share, and the default worker count. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and the public `ScoresReader`. |
| `summary.py` | `Summary` and `Summary.of`: the equal-weight mean of every metric over a set of `Score`s. |

## Contracts

- Scoring composes and the metrics compute: `Scorer` builds each `ScoredPrefix` from a forecast and its case's trace, and never reads a field of `Metrics`. It reaches the metrics only through `Metrics.of`, `Metrics.compute`, and `NAMES`.
- Forecasts are trusted: they were checked by `forecast_batches` when sampled, so scoring checks them again nowhere.
- `Scorer` scores in its caller's process and knows nothing of workers. It keeps only each case's activities and inter-event minutes, so `Workers` sends one light copy to each process.
- The scores file mirrors the generations file: one row per prefix, the `_artifact.PREFIX_FIELDS` columns then one float64 column per metric, named and ordered as `_metrics.metrics.NAMES`, in the order of the generations file, each batch written as soon as it is scored. Scoring reads the generations file in batches of `score_batch_size`, which bounds the memory of one kernel solve and owes nothing to the batch size the forecasts were sampled with. Its `Provenance` names the model, the task, and the generations file.
- A score holds no observed data, such as the observed suffix length: a breakdown by it reads the task.
