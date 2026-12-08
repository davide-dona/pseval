# Preprocessing Guide

Preprocessing reads, filters, and splits an original log into the three splits of a task. It is internal: `Task.build` drives it, then fits the state of the train split and writes it.

## Layout

| Module | Owns |
| --- | --- |
| `timed_case.py` | `TimedCase`, one case while its event timestamps are still needed, and `cases_of`, which gathers the rows of an original log into its cases. |
| `filters.py` | The outlier filter and the late-start filter, on cases. |
| `split.py` | Sorting cases and `out_of_time_split`, which returns the task `Splits`, each test case with its scored prefix lengths. |
| `pipeline.py` | `read_original`, `length_cutoff`, and `split_log`: reading an original log into its cases, then filtering, sorting, and splitting them. |

## Contracts

- Preprocessing consumes the recipe but does not define it: `Recipe`, `Source`, and `Protocol` belong to `_task`. Preprocessing never names a task file and never imports `_task.task`, which imports it.
- `read_original` is the border of an original log and makes every check a log needs, since log types check nothing. It drops the events missing a case id, which belong to no case, before any other check or filter. It refuses a log lacking a structural column or missing an activity or a timestamp, and a case column that is structural, absent, or varies within a case. A missing resource is allowed. It renames nothing: the `Source` names pick the structural columns, and every other column keeps its original name.
- pandas reads the CSV and nothing more: `read_original` turns the rows into `TimedCase` objects, and every filter, the sort, and the split work on cases. `read_original` turns the timestamps into naive UTC, whatever time zone the log gives, so every filter, the split, and `case_start` use it.
- After the split, timestamps survive only as each case's `case_start`: an event's time is its inter-event minutes, each one division of the integer gap by a minute, correctly rounded for any gap under 2**53 ticks (about 104 days at nanosecond resolution).
- `split_log` fixes the order: the outlier filters on the log as read, then the late-start filter, then sorting, inter-event minutes, and the split. Reordering them changes which cases survive.
- One duration W, the `max_duration_percentile` of durations in the log as read, is both the outlier cut and the end window width, as Weytjens and De Weerdt (2021) require: the window must be at least the longest kept case, so every case starting before it is seen finishing. The window ends at the last event the outlier filter leaves.
- The case length cutoff is a filter only, not the sample length cap: `Metadata.fit` derives the cap from the train split.
- The split is out of time. Cases are ranked by start, ties broken by case id, and the separation is the start at the `1 - test_fraction` quantile:
    1. train keeps the cases finished before the separation;
    2. test keeps the cases still running at it, and scores them from their first prefix reaching past it, so every scored prefix ends after all of train;
    3. test scores no prefix ending inside the end window, where only the cases short enough to finish still run.
- Validation is the latest-starting `validation_fraction` of the train cases, the paper's own validation. It is biased toward short remaining times near the separation, since a long case starting just before it is not finished. Debiasing it would need a gap of W before the separation, which leaves BPIC 2019 almost no train, so the bias is documented instead.
- Preprocessing fits nothing: `Task.build` fits the state of the train split.
- A build is deterministic: stable sorts, ties broken by case id, and canonical outputs. To check a task, rebuild it from its `recipe.json` in the locked environment and compare the digests.
