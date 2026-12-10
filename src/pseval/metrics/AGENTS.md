# Metrics Guide

## Layout

| Module | Owns |
| --- | --- |
| `_pairing.py` | `Pairing`, a forecast with the case it is scored against: the one input of every metric. |
| `_score.py` | The public `Score`, every metric of one prefix by name, as `Forecast` holds its samples. |
| `_base.py` | The public `Family`; `Metric`, one metric computed from its family's view of a prefix, and `FamilyMetrics`, the interface of a family. |
| `_evaluator.py` | `FAMILIES`, the column order, the public `metric_names`, and `Evaluator`, every family built from a task, which turns a batch of pairings into `Score`s. |
| `_families/` | One `FamilyMetrics` subclass per `Family`, with the state it reads, its view, and its metrics. `scalar_view.py` and `kernel_view.py` hold the views and metric functions two families share. |
| `_scoring_rules.py` | The fair CRPS, the randomized PIT and its seeded noise, the fair kernel score, and their spread terms. |
| `_signature/` | The signature kernel: `embedding.py` the paths, `kernel.py` the joint and activity kernels over pairings, `gram.py` the normalized kernels, `solver.py` the pySigLib call. |

## Contracts

- A family reads only `Pairing`s and derives everything else itself: paths, kernels, completed traces, lengths, remaining times. Its metrics read only its views. No module outside the family computes a value for them.
- Metrics are computed per batch in two steps. `FamilyMetrics.views` does the family's batched work once for all the batch's pairings, such as the signature kernel or the Declare check, and returns one view per pairing. Each `Metric.compute` then reads one pairing's view alone and returns one float.
- A family declares its metrics once, in `metrics`, each with its name, whether it is proper, and its `compute`, in column order. No other place writes a metric's name.
- A family builds the state it reads from the task, and the device it solves on, in `of`, and nothing outside the family names that state. A family that reads neither keeps the default `of`.
- A column is registered by listing its family in `FAMILIES`; their order there, then within `metrics`, is the order of `Score.values` and of the scores file columns, and follows `Family`.
- `Pairing` holds the case and the forecast; its prefix and observed suffix are read-only views of the case, so scoring copies nothing.
- Samples and the observed suffix stay separate values from `Pairing` to every metric, and the kernels as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position, except where an external call takes one flat batch: `ConformanceMetrics` checks every completed trace in one call and splits the result back per pairing, and `_signature/solver.py` gathers the paths into one table of points for pySigLib.
- Only the signature kernel reads the vocabulary: it codes each activity as a path axis, and every activity unseen in train as `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.
