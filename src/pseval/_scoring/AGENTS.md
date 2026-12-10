# Scoring Guide

Scoring pairs each forecast with the case it answers, hands the pairings to the metrics, and writes or summarizes the `Score`s they return.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | `Scorer`: one split's cases and the task's `Evaluator`, and the `Score`s of a batch of forecasts. |
| `score.py` | `score`: a generations file scored in worker processes and written as a scores file. |
| `validation.py` | `validate`: a model sampled and scored on the validation split, summarized in memory. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and the public `ScoresReader`. |
| `summary.py` | `Summary` and `Summary.of`: the equal-weight mean of every metric over a set of `Score`s. |

## Contracts

- Scoring composes and the metrics compute: scoring builds each `Pairing` from a forecast and its case, and never names a metric's state, such as the vocabulary, the Declare model, or the signature kernel. It reaches the metrics only through `Evaluator` and `metric_names`.
- Forecasts are trusted: they were checked by `forecast_batches` when sampled, so scoring checks them again nowhere.
- `Scorer` holds everything a worker needs, the device included, and is sent to each worker once. Its cases drop their case and event attributes, which no metric reads, so the copy stays light.
- The scores file mirrors the generations file: one row per prefix, the `_artifact.PREFIX_FIELDS` columns then one float64 column per metric, in `metric_names()` order, and one block per generations block, written as soon as it is scored, in file order. Its `Provenance` names the model, the task, and the generations file.
- A score holds no observed data, such as the observed suffix length: a breakdown by it reads the task.
