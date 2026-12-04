# Scoring Guide

Scoring turns a generations file into a scores file and reduces the scores to the numbers a paper reports.

## Layout

| Module | Owns |
| --- | --- |
| `score.py` | `score`: the worker pool that scores a generations file block by block. |
| `store.py` | The scores Parquet schema, `ScoresWriter` and `Scores`. |
| `summary.py` | `Summary`: equal-weight means, overall and by prefix and suffix length, and `Summary.skill`. |
| `skill.py` | `skill`: each proper score against a reference's scores. |
| `reference.py` | The unconditional reference model, `score_reference` and `published_reference`. |
| `validation.py` | `validate`: in-memory means over the validation prefixes, for model selection. |

## Contracts

- `score` rejects a generations file from another benchmark and otherwise trusts it: its forecasts were checked once, in `forecast_batches`.
- Workers are spawned, not forked, so each opens its own CUDA context. `score` reads the test split once and sends its `Log.core()` to every worker, which scores one block per task. Rows are written in file order.
- The file holds one row per test prefix:
    1. the `artifact.PREFIX_FIELDS` columns (`case_id`, `prefix_length`) and `suffix_length`;
    2. one float64 column per `METRIC_NAMES` entry.

    Its `Provenance` names the model and the digests of the benchmark and the generations file.
- Every mean weighs prefixes equally and sums with `math.fsum`, so row order never changes a reported number.
- `skill` is `1 - mean / reference mean` over `PROPER_METRIC_NAMES`, overall and per length bucket, computed by `Summary.skill`. Both scores must name the same benchmark and the same prefixes. Ranking by skill equals ranking by the mean.
- The reference samples real train suffixes regardless of the prefix, from a fixed seed. `score_reference` runs it through `generate` and `score` like any other model and keeps no generations, so the `generations` digest of its provenance cannot be checked.
- Reference scores are a result on a benchmark, not part of it: the benchmark digest does not cover them, and they are not bitwise reproducible across devices.
- `validate` reads only the validation split and scores every validation prefix, so every model is selected on the same ones. It samples through `forecast_batches`, as `generate` does, so its forecasts are checked before they are scored.
