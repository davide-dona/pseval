# Preprocessing Guide

Preprocessing turns an original log into a benchmark directory. It is the maintainer's tool, and the only code that builds benchmarks.

## Layout

| Module | Owns |
| --- | --- |
| `filters.py` | Case duration and length measures, and the case filters. |
| `split.py` | Sorting, inter-event minutes, and `OutOfTimeSplit`, the three splits as `Log`s. |
| `pipeline.py` | `read_original`, `length_cutoff`, and `split_log`: reading an original log, then filtering, sorting, and splitting it. |
| `build.py` | `build`: fits the scorer on train and hands every piece to `benchmark.write`. |

## Contracts

- Preprocessing consumes the recipe but does not define it: `Recipe`, `Source`, and `Protocol` belong to `pseval.benchmark`. `pseval.preprocessing` exports only `build`, which never names a benchmark file.
- `read_original` renames the `Source` columns to the canonical ones. It refuses a log whose other columns already use a canonical name, and a case column that varies within a case.
- After the split, timestamps survive only as each case's `case_start`: an event's time is its inter-event minutes.
- `split_log` fixes the order: the outlier filters on the log as read, then the late-start filter, then sorting, inter-event minutes, and the split. Reordering them changes which cases survive.
- The case length cutoff is a filter only, not the sample length cap: `benchmark.write` derives the cap from the splits.
- The split is out of time. Cases are ranked by start, ties broken by case id, and the separation is the start at the `1 - test_fraction` quantile:
    1. train keeps the cases finished before the separation;
    2. test keeps the cases still running at it, and scores them from their first prefix reaching past it, so every scored prefix ends after all of train.
- Validation is a seeded random sample of whole train cases, not a time slice: a slice would lose its long cases to test, and face shorter remaining times than test does.
- Everything fitted, the vocabulary, the Declare model, and the kernel calibration, is fitted on train alone, through `Scorer.fit`.
- A build is deterministic: stable sorts, seeds from the protocol, and canonical outputs. To check a benchmark, rebuild it from its `recipe.json` in the locked environment and compare the digests.
- `build` scores nothing: the reference is scored apart, by `score_reference`.
