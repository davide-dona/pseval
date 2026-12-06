# Preprocessing Guide

Preprocessing reads, filters, and splits an original log into the three splits of a benchmark. It is internal: `Benchmark.build` drives it, then fits the state of the train split and writes it.

## Layout

| Module | Owns |
| --- | --- |
| `filters.py` | Case duration and length measures, the outlier filter, and the late-start filter. |
| `split.py` | Sorting, inter-event minutes, and `out_of_time_split`, which returns the benchmark `Splits`. |
| `pipeline.py` | `read_original`, `length_cutoff`, and `split_log`: reading an original log, then filtering, sorting, and splitting it. |

## Contracts

- Preprocessing consumes the recipe but does not define it: `Recipe`, `Source`, and `Protocol` belong to `_benchmark`. Preprocessing never names a benchmark file and never imports `_benchmark.benchmark`, which imports it.
- `read_original` renames the `Source` columns to the canonical ones. It refuses a log whose other columns already use a canonical name, and a case column that varies within a case.
- After the split, timestamps survive only as each case's `case_start`: an event's time is its inter-event minutes.
- `split_log` fixes the order: the outlier filters on the log as read, then the late-start filter, then sorting, inter-event minutes, and the split. Reordering them changes which cases survive.
- One duration W, the `max_duration_percentile` of durations in the log as read, is both the outlier cut and the end window width, as Weytjens and De Weerdt (2021) require: the window must be at least the longest kept case, so every case starting before it is seen finishing. The window ends at the last event the outlier filter leaves.
- The case length cutoff is a filter only, not the sample length cap: `Metadata.fit` derives the cap from the train split.
- The split is out of time. Cases are ranked by start, ties broken by case id, and the separation is the start at the `1 - test_fraction` quantile:
    1. train keeps the cases finished before the separation;
    2. test keeps the cases still running at it, and scores them from their first prefix reaching past it, so every scored prefix ends after all of train;
    3. test scores no prefix ending inside the end window, where only the cases short enough to finish still run.
- Validation is the latest-starting `validation_fraction` of the train cases, the paper's own validation. It is biased toward short remaining times near the separation, since a long case starting just before it is not finished. Debiasing it would need a gap of W before the separation, which leaves BPIC 2019 almost no train, so the bias is documented instead.
- Preprocessing fits nothing: `Benchmark.build` fits the state of the train split.
- A build is deterministic: stable sorts, ties broken by case id, and canonical outputs. To check a benchmark, rebuild it from its `recipe.json` in the locked environment and compare the digests.
