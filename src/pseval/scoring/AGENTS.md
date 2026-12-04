# Scoring Guide

Scoring turns a generations file into a scores file, one row per test prefix, and reduces scores
to the numbers a paper reports. It also scores validation prefixes in memory for model selection.

## Layout

| Module | Owns |
| --- | --- |
| `score.py` | `score`: the benchmark digest check and the spawned worker pool over blocks, writing the rows `Scorer.score` returns. |
| `store.py` | The scores Parquet schema, `ScoresWriter`, and `Scores`, which reads itself, on the `pseval.artifact` base. |
| `summary.py` | `Summary`: equal-weight means overall and by prefix and true suffix length, and `Summary.skill`, their skill against a reference's means. |
| `skill.py` | `skill`: each proper score against a reference's scores, overall and by length. |
| `reference.py` | The unconditional reference: its model, `score_reference`, which scores it on a benchmark, and `published_reference`, which reads a published benchmark's pinned reference scores from the Hub. |
| `validation.py` | `validate`: in-memory means over every validation prefix, as a `Summary`, writing no file. |

## Contracts

- `score` rejects a generations file from another benchmark digest and otherwise trusts it: only
  `generate` writes one, and it checked every forecast and answered every test prefix.
  `Scorer.score` scores without checking; `forecast_batches` checks forecasts once, right after
  sampling.
- Workers are spawned, not forked, so each opens its own CUDA context. `score` reads the test
  split once and sends its `Log.core()`, the case ids, activities, and inter-event minutes that
  scoring reads, with the scorer and the device to every worker, which opens its own
  generations file, gets `1 / processes` of the device memory when the device is CUDA, and
  scores one block per task. Without `workers`,
  one process per CPU starts, at most `MAX_DEFAULT_WORKERS`. Results are written in file order.
- The scores file stores the `artifact.PREFIX_FIELDS` columns (`case_id`, `prefix_length`),
  `suffix_length`, then `METRIC_NAMES` as float64, and a `Provenance` with the generations' model name and
  the digests of the benchmark and the generations file. `Scores.read` checks the file's columns
  against the module's `SCHEMA` and raises `ValueError` on any other file.
- Every mean weighs prefixes equally and sums with `math.fsum`, so row order never changes a
  reported number.
- `skill` is `1 - mean / reference mean` over `PROPER_METRIC_NAMES`, overall and in every length
  bucket, computed by `Summary.skill`. It requires the scores and the reference scores to name
  the same benchmark and to score the same prefixes. Ranking by skill equals ranking by the mean.
- The reported reference is the unconditional model of `reference.py`: it samples real train
  suffixes regardless of the prefix, from a fixed seed. `score_reference` generates and scores it
  through `generate` and `score`, exactly like any other model, and keeps no generations, so the
  `generations` digest of its provenance cannot be checked. Its scores are a result on the
  benchmark, never part of it: the benchmark digest does not cover them, and they are not
  guaranteed bitwise reproducible across devices. A published benchmark's reference scores are pinned by
  their file digest instead, which `published_reference` checks.
- `validate` reads only the validation split. Selection never touches test prefixes. It scores
  every validation prefix, so every model is selected on the same ones, and it samples them
  through `model.forecast_batches`, as `generate` does, which checks each batch before it is
  scored.
