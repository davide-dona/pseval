# Metrics Guide

## Layout

| Module | Owns |
| --- | --- |
| `_pairing.py` | `Pairing`, a forecast with the case it is scored against: the one input of every metric. |
| `_base.py` | The public `Family`, `Metric`, the description of one column, and `FamilyMetrics`, the interface of a family. |
| `_evaluator.py` | `FAMILIES`, the column order, the public `metric_names`, and `Evaluator`, every family built from a task. |
| `_families/` | One `FamilyMetrics` subclass per `Family`, with the state it reads and the values its metrics share. |
| `_scoring_rules.py` | The fair CRPS, the randomized PIT and its seeded noise, the fair kernel score, and their spread terms. |
| `_signature/` | The signature kernel: `embedding.py` the paths, `kernel.py` the joint and activity kernels over pairings, `gram.py` the normalized kernels, `solver.py` the pySigLib call. |

## Contracts

- A metric reads only `Pairing`s and derives everything else itself: paths, kernels, completed traces, lengths, remaining times. No module outside its family computes a value for it.
- Metrics are computed per batch: `FamilyMetrics.compute` takes the batch's pairings and returns one `[B]` float64 column per metric, so the signature kernel and the Declare checker each run once per batch.
- A family computes all its metrics together, so the values they share, such as a kernel or the sampled lengths, are computed once. It declares its metrics in `metrics`, in column order, and returns exactly those columns.
- A family builds the state it reads from the task in `of`, and nothing outside the family names that state. A family that reads none keeps the default `of`.
- A column is registered by listing its family in `FAMILIES`; their order there, then within `metrics`, is the scores file column order and follows `Family`.
- `Pairing` holds the case and the forecast; its prefix and observed suffix are read-only views of the case, so scoring copies nothing.
- Samples and the observed suffix stay separate values from `Pairing` to every metric, and the kernels as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position, except where an external call takes one flat batch: `ConformanceMetrics` checks every completed trace in one call and splits the result back per pairing, and `_signature/solver.py` gathers the paths into one table of points for pySigLib.
- Only the signature kernel reads the vocabulary: it codes each activity as a path axis, and every activity unseen in train as `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.
