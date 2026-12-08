# Scoring Guide

Scoring pairs each forecast with the case it answers, hands the pairings to the metrics, and writes or summarizes the result.

## Layout

| Module | Owns |
| --- | --- |
| `batch.py` | `Scorer`: one split's cases and the task's `Evaluator`, and the scores table of a batch of forecasts. |
| `score.py` | `score`: a generations file scored in worker processes and written as a scores file. |
| `validation.py` | `validate`: a model sampled and scored on the validation split, summarized in memory. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and `Scores`, a scores file read back. |
| `summary.py` | `Summary` and `summarize`: the equal-weight mean of every metric. |

## Contracts

- Scoring composes and the metrics compute: scoring builds each `Pairing` from a forecast and its case, and never names a metric's state, such as the vocabulary, the Declare model, or the signature kernel. It reaches the metrics only through `Evaluator` and `metric_names`.
- Forecasts are trusted: they were checked by `forecast_batches` when sampled, so scoring checks them again nowhere.
- `Scorer` holds everything a worker needs and is sent to each worker once. Its cases drop their case and event attributes, which no metric reads, so the copy stays light.
- `Scorer.score` returns a `pyarrow.Table` of `store.SCHEMA`, built column by column; the scores file and `validate` both start from those tables.
