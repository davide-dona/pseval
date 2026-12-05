# Preprocessing Guide

Preprocessing reads, filters, and splits an original log into the three splits of a benchmark. It is internal: `Benchmark.build` drives it, then fits and writes every component.

## Layout

| Module | Owns |
| --- | --- |
| `filters.py` | Case duration and length measures, and the case filters. |
| `split.py` | Sorting, inter-event minutes, and `out_of_time_split`, which returns the benchmark `Splits`. |
| `pipeline.py` | `read_original`, `length_cutoff`, and `split_log`: reading an original log, then filtering, sorting, and splitting it. |

## Contracts

- Preprocessing consumes the recipe but does not define it: `Recipe`, `Source`, and `Protocol` belong to `_benchmark`. Preprocessing never names a benchmark file and never imports `_benchmark.benchmark`, which imports it.
- `read_original` renames the `Source` columns to the canonical ones. It refuses a log whose other columns already use a canonical name, and a case column that varies within a case.
- After the split, timestamps survive only as each case's `case_start`: an event's time is its inter-event minutes.
- `split_log` fixes the order: the outlier filters on the log as read, then the late-start filter, then sorting, inter-event minutes, and the split. Reordering them changes which cases survive.
- The case length cutoff is a filter only, not the sample length cap: `GenerationLimits.fit` derives the cap from the splits.
- The split is out of time. Cases are ranked by start, ties broken by case id, and the separation is the start at the `1 - test_fraction` quantile:
    1. train keeps the cases finished before the separation;
    2. test keeps the cases still running at it, and scores them from their first prefix reaching past it, so every scored prefix ends after all of train.
- Validation is a seeded random sample of whole train cases, not a time slice: a slice would lose its long cases to test, and face shorter remaining times than test does.
- Preprocessing fits nothing: `Benchmark.build` fits every component.
- A build is deterministic: stable sorts, seeds from the protocol, and canonical outputs. To check a benchmark, rebuild it from its `recipe.json` in the locked environment and compare the digests.
