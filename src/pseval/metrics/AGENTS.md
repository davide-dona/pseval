# Metrics Guide

## Layout

| Module | Owns |
| --- | --- |
| `_pair.py` | `ForecastPair`, a forecast with the prefix and observed suffix it is scored against: the one input of every metric. |
| `_base.py` | The public `Family`; `Metric`, a metric's name and whether it is proper; and `FamilyMetrics`, the interface of a family. |
| `_registry.py` | `FAMILIES`, the metrics of each `Family`; the public `metric_names`; and `build_families`, every family built from a task. |
| `_families/` | One `FamilyMetrics` subclass per `Family`, with the state it reads and the values of its metrics. |
| `_scoring_rules.py` | The fair CRPS, the randomized PIT and its seeded noise, the fair kernel score, their spread terms, and `scalar_scores`, the three scores of a scalar quantity. |
| `_signature/` | The signature kernel: `embedding.py` the paths, `kernel.py` the joint and activity kernels over forecast pairs, `gram.py` the normalized kernels, `solver.py` the pySigLib call. |

## Contracts

- A `ForecastPair` holds everything a metric may read of one prefix: the forecast, the prefix's activities, and the observed suffix. A family derives everything else itself: paths, kernels, completed traces, lengths, remaining times. No module outside the family computes a value for it.
- A family computes its metrics for a whole batch in `values`, so batched work such as the signature kernel or the Declare check runs once per batch. `values` returns one tuple per pair, its values in the order of `metrics`.
- A family declares its metrics once, in `metrics`, each with its name and whether it is proper, in column order. No other place writes a metric's name.
- A family builds the state it reads from the task, and the device it solves on, in `of`, and nothing outside the family names that state. A family that reads neither keeps the default `of`.
- `FAMILIES` maps every `Family` to its metrics, and is always read in `Family` order: that order, then the order within `metrics`, is the order of `Score.values` and of the scores file columns.
- Samples and the observed suffix stay separate values from `ForecastPair` to every metric, and the kernels as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position, except where an external call takes one flat batch: `ConformanceMetrics` checks every completed trace in one call and splits the result back per pair, and `_signature/solver.py` gathers the paths into one table of points for pySigLib.
- Only the signature kernel reads the vocabulary: it codes each activity as a path axis, and every activity unseen in train as `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.
