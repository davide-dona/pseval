# Metrics Guide

The metrics are a fixed set, internal to pseval, that users meet only as the `group/metric` keys
of a `Score`, a `Summary` and a scores file. `docs/concepts/metrics/` documents each one,
including whether it is proper and whether it ranks. Neither exists in code, and a group is only a module of `groups/`.

## Layout

| Module | Owns |
| --- | --- |
| `metrics.py` | `NAMES`, every metric in column order, and `Metrics`: the state fitted on train the metrics read and the device, gathered from a task, and `compute`, every metric of a batch by name. |
| `scored_prefix.py` | `ScoredPrefix`: a forecast with its prefix's activities and the suffix observed after it. |
| `groups/` | One module per metric group, `joint`, `activity`, `suffix_length`, `remaining_time`, `conformance`, and `distance`: its `NAMES` and the `values` function that computes them for a batch. |
| `distances.py` | The exact, bigram, and normalized Damerau-Levenshtein distances between activity code sequences, and the `Kernels` `1 - d` of each prefix, the distance computed once per distinct sample. |
| `scoring_rules.py` | The scoring rules the groups share: the fair kernel score and its spread term, and the fair CRPS, its spread term, and the randomized PIT with its seeded noise. |
| `signature/` | The signature kernel: `embedding.py` the paths, `kernel.py` the normalized joint and activity kernels of a batch, each distinct path and pair solved once, `solver.py` the pySigLib call. |

## Contracts

- Each module of `groups/` computes one group, the part of a metric name before `/`. It declares its names once, in `NAMES`, and returns one dict per prefix keyed by them. No other place writes a metric's name. `metrics.NAMES` concatenates them; it is the column order of the scores file.
- `Metrics.compute` calls each group module explicitly, once per batch, so batched work such as the signature kernel or the Declare check runs once per batch. There is no registry: adding a metric means adding it to one group's `NAMES` and values.
- A `ScoredPrefix` holds everything a metric may read of one prefix. A module derives everything else itself: paths, kernels, completed traces, lengths, remaining times.
- `Metrics` holds plain values only, so it is copied to each scoring process. Each module receives the state it reads as arguments, never `Metrics` whole.
- A metric depends on the model's samples. A number of the data alone, such as the observed conformance rate, belongs to the task (`DeclareModel.conformance_rate`, stored in its metadata), never here.
- Samples and the observed suffix stay separate values from `ScoredPrefix` to every metric, and the kernels as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position, except where an external call takes one flat batch: `groups/conformance.py` checks every completed sample in one call and splits the result back per prefix, and `signature/solver.py` gathers the paths into one table of points for pySigLib.
- Only the signature kernel and the distance kernels read the vocabulary: they code each activity, the signature kernel as a path axis, and every activity unseen in train as `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.
