# Scoring Guide

Scoring turns a generations file into a scores file and reduces the scores to the numbers a paper reports.

## Layout

| Module | Owns |
| --- | --- |
| `batch.py` | `score_batch`: scores rows for a batch of forecasts in memory, from a benchmark's vocabulary, Declare model, and time scale, which also set the path embedding. |
| `score.py` | `score`: the worker pool that scores a generations file block by block. |
| `store.py` | The scores Parquet schema, `ScoresWriter` and `Scores`. |
| `summary.py` | `Summary`: the equal-weight mean of every metric. |
| `validation.py` | `validate`: in-memory means over the validation prefixes, for model selection. |

## Contracts

- `score_batch` trusts its forecasts, which have at least two samples, so no metric guards smaller counts.
- `score` rejects a generations file from another benchmark and otherwise trusts it: its forecasts were checked once, in `forecast_batches`.
- Workers are spawned, not forked, so each opens its own CUDA context. `score` reads the test split once and sends its `Log.core()` to every worker, which scores one block per task. Rows are written in file order.
- The file holds one row per test prefix:
    1. the `artifact.PREFIX_FIELDS` columns (`case_id`, `prefix_length`) and `suffix_length`;
    2. one float64 column per registered metric, in `metrics.metric_names()` order.

    Its `Provenance` names the model and the digests of the benchmark and the generations file.
- Every mean weighs prefixes equally and sums with `math.fsum`, so row order never changes a reported number.
- `validate` reads only the validation split and scores every validation prefix, so every model is selected on the same ones. It samples through `forecast_batches`, as `generate` does, so its forecasts are checked before they are scored.
