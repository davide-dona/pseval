# Preprocessing Guide

Preprocessing turns an original log into a benchmark directory. It is the maintainer's tool, not
part of the model author's workflow, and the only code that builds benchmarks.

## Layout

| Module | Owns |
| --- | --- |
| `filters.py` | Case duration and length measures and the case filters. |
| `split.py` | Log sorting, inter-event minutes, and `OutOfTimeSplit` with its shortest scored prefix lengths. |
| `pipeline.py` | Reading an original log by its spec, `length_cutoff`, and `split_log`, the full filter, sort, and split order, returning an `OutOfTimeSplit`. |
| `build.py` | `build`, the only way to make a benchmark: it fits the scorer on train, sets the sample length cap, hands every piece to `benchmark.write`, and scores the reference. |

The benchmark directory format, `DatasetSpec`, the digest, loading, and `TestSet` live in the
[`pseval.benchmark`](../benchmark/AGENTS.md) package. Preprocessing never names a benchmark file.

## Contracts

- `build` refuses an original log whose hash differs from its spec's `original_sha256`.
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
  face far shorter remaining times than test's.
- Everything fitted, the vocabulary, both Declare models, and the signature kernel calibration,
  is fitted on train alone through `Scorer.fit`. The sample length cap is not fitted: it is the
  case length cutoff, a filter read off the full log, minus one, since a prefix holds an event.
- A build must be deterministic: stable sorts, seeds from the spec, and canonical outputs. To
  check a benchmark, build from its `spec.json` and original log into a scratch root and compare
  the two digests. The Parquet bytes depend on the locked pandas and pyarrow versions, so build
  in the locked environment.
- The reference model `Unconditional` lives in `pseval.scoring.reference` and is generated and
  scored through `generate` and `score`, exactly like any other model.
