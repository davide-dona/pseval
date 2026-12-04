# Preprocessing Guide

Preprocessing turns an original log into a benchmark directory. It is the maintainer's tool, not
part of the model author's workflow, and the only code that builds benchmarks.

## Layout

| Module | Owns |
| --- | --- |
| `filters.py` | Case duration and length measures and the case filters. |
| `split.py` | Log sorting, inter-event minutes, and `OutOfTimeSplit`, whose three splits are `Log`s holding each case's shortest scored prefix length. |
| `pipeline.py` | Reading an original log by its `Source`, and by the `Protocol` `length_cutoff` and `split_log`, the full filter, sort, and split order, returning an `OutOfTimeSplit`. |
| `build.py` | `build`, the only way to make a benchmark: it fits the scorer on train and hands every piece to `benchmark.write`. |

Preprocessing consumes the recipe but defines none of it: `Recipe`, `Source`, and `Protocol`
belong to [`pseval.benchmark`](../benchmark/AGENTS.md) and are exported from `pseval`.
`pseval.preprocessing` exports only `build`, and never names a benchmark file. Maintainers run
it from the command line through `uv run python -m scripts.publish`, which builds a published
benchmark from a recipe file and publishes it; the script lives outside the package and never
ships.

## Contracts

- `build(recipe, log_path, directory)` writes exactly `directory`. Each step reads only its part
  of the recipe: `read_original` the `Source`, the filters, split, and `Scorer.fit` the
  `Protocol`.
- `read_original` renames the `Source`'s structural columns to the canonical ones and refuses a
  log whose other columns already hold a canonical name (`case_id`, `activity`, `resource`,
  `timestamp`, `case_start`, or `inter_event_minutes`), which the renaming or the split would
  duplicate. It also refuses a `Source.case_columns` entry that is not one of those other
  columns, or that varies within a case. The split moves the case columns from the events to the
  cases, once per case, and stores timestamps only as each case's `case_start`, the timestamp of
  its first event: after the split, an event's time is its inter-event minutes.
- `split_log` fixes the order: outlier percentiles of duration and length on the log as read,
  then the late-start filter on what they leave, then sorting, inter-event minutes, and the
  split. Reordering these steps changes which cases survive.
- The split is out of time. Cases are ranked by start with a stable sort, ties broken by case
  id, and the separation is the start of the case ranked at the `1 - test_fraction` quantile.
  Train keeps cases finished before the separation; test keeps cases still running at it. A test
  case ranked before the separation keeps its earlier events, and its shortest scored prefix is
  the first reaching past the separation. An earlier prefix ends before
  train does, so the model would predict it with training data from its future; every scored
  prefix ends after all of train.
- Validation is a seeded random sample of whole train cases, not a time slice: a slice ending at
  the separation would lose every long case starting inside it to test, so its prefixes would
  face far shorter remaining times than test's. Every split stores its shortest scored prefix
  length per case (1 on train and validation), so an out-of-time validation with its own
  crossing cases would change `split.py` alone.
- Everything fitted, the vocabulary, both Declare models, and the signature kernel calibration,
  is fitted on train alone through `Scorer.fit`. The sample length cap is not set by `build`:
  `benchmark.write` stores it from the splits (see the benchmark guide), and the case length cutoff is
  a filter only.
- A build must be deterministic: stable sorts, seeds from the protocol, and canonical outputs. To
  check a benchmark, build from its `recipe.json` and original log into a scratch directory and
  compare the two digests. The Parquet bytes depend on the locked pandas and pyarrow versions, so build
  in the locked environment.
- `build` scores nothing: the reference scores are a result on the benchmark, scored apart by
  `pseval.score_reference` (see the scoring guide).
