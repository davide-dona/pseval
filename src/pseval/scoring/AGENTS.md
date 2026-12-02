# Scoring Guide

Scoring turns a generations file into a scores file, one row per test prefix, and reduces scores
to the numbers a paper reports. It also scores validation prefixes in memory for model selection.

## Layout

| Module | Owns |
| --- | --- |
| `score.py` | `score`: the benchmark digest check and the spawned worker pool over blocks. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and `Scores`, which reads itself, on the `pseval.artifact` base. |
| `summary.py` | `Summary`: equal-weight means, or their skill, overall and by prefix and true suffix length. |
| `skill.py` | `skill`: each proper score against the benchmark's unconditional reference, overall and by length. |
| `reference.py` | `Unconditional`, the reference model whose scores every benchmark stores. |
| `validation.py` | `validate`: in-memory means over the validation prefixes, every one or a seeded subset, as a `Summary`, writing no file. |

## Contracts

- `score` rejects a generations file from another benchmark digest and otherwise trusts it: only
  `generate` writes one, and it checked every forecast and answered every test prefix.
  `Scorer.score` scores without checking; `forecast_batches` checks forecasts once, right after
  sampling.
- Workers are spawned, not forked, so each opens its own CUDA context. `score` reads the test
  split once and sends it with the scorer to every worker, which opens its own generations file,
  gets `1 / processes` of the GPU memory, and scores one block per task. Without `workers`,
  one process per CPU starts, at most `MAX_DEFAULT_WORKERS`. Results are written in file order.
- The scores file stores the `artifact.PREFIX_FIELDS` columns (`case_id`, `prefix_length`),
  `suffix_length`, then `METRIC_NAMES` as float64, and a `Record` with the generations' model name and
  the digests of the benchmark and the generations file. `Scores.read` checks the file's columns
  against the module's `SCHEMA` and raises `ValueError` on any other file.
- Every mean weighs prefixes equally and sums with `math.fsum`, so row order never changes a
  reported number.
- `skill` is `1 - mean / reference mean` over `PROPER_METRIC_NAMES`, overall and in every length
  bucket, returned as a `Summary`. It checks only that the scores name the benchmark: both they and
  the reference cover every test prefix. Ranking by skill equals ranking by the mean.
- `validate` reads only the validation split. Selection never touches test prefixes. Its
  `max_prefixes` subset is chosen from `seed`, so every model selected with one seed reads the
  same prefixes, and it samples them through `model.forecast_batches`, as `generate` does, which
  checks each batch against the contract before it is scored.
