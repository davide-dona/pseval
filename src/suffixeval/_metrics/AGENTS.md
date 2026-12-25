# Metrics Guide

What the metrics of both settings share. The metrics themselves live in `point/_metrics/` and `probabilistic/_metrics/`. They are fixed sets that users meet only as the `group/metric` keys of a `Score`, a `Summary` and a scores file.

## Layout

| Module | Owns |
| --- | --- |
| `metric_set.py` | `MetricSet`, the interface of a setting's metrics: their `names` in column order, and `compute` for a batch. |
| `scored_prefix.py` | `ScoredPrefix`: a model's answer with its prefix's activities and the suffix observed after it. |
| `edit_distance.py` | The normalized Damerau-Levenshtein distance, and the activity codes it compares. |
| `conformance.py` | Whether each case a model completes satisfies the Declare model. |
| `remaining_time.py` | The remaining time of a suffix, in days. |

## Contracts

- A computation belongs here only when both settings use it. No module here names a setting or a metric.
- A `ScoredPrefix` holds everything a metric may read of one prefix. A metric derives everything else itself.
- A metric depends on the model's answer. A number of the data alone, such as the observed conformance rate, belongs to the task (`DeclareModel.conformance_rate`, stored in its metadata), never here.
- Activities are compared through the vocabulary, every activity unseen in train being `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.

In each setting's `_metrics/`:

- `groups/` holds one module per metric group, the part of a metric name before `/`. It declares its names once, in `NAMES`, and its `values` function returns one dict per prefix keyed by them. No other place writes a metric's name.
- `metrics.py` concatenates them into `NAMES`, the column order of the scores file, and its `Metrics` implements `MetricSet`. It calls each group explicitly, once per batch, so batched work runs once. There is no registry: adding a metric means adding it to one group's `NAMES` and values.
- `Metrics` holds plain values only. Each group receives the state it reads as arguments, never `Metrics` whole.
- `docs/concepts/metrics/` documents each metric, one page per setting and group.
