# Metrics Guide

Metrics score the `K` samples of a prefix against its observed suffix, from `MetricInputs` in vocabulary codes. The fitted state they read, the vocabulary, Declare model, and time scale components, belongs to `benchmark`, and turning forecasts into scores rows belongs to `scoring`.

## Layout

| Module | Owns |
| --- | --- |
| `base.py` | `Family`, `Metric`, a scores column, the `REGISTRY` of every metric, and `select`, `metric_names`, and `compute` over it. |
| `inputs.py` | `Pairing`, a prefix and its `K + 1` suffixes in codes, and `MetricInputs`, the values its metrics share. |
| `families/` | One module per `Family`, holding its `Metric` subclasses, the only place a column is named. |
| `scoring_rules.py` | Pure numeric scoring rules: CRPS, kernel score, their spreads, and randomized PIT. |
| `signature/embedding.py` | `PathEmbedding`, `Paths`, and `fit_time_scale`: the path embedding of suffixes and its time scale formula. |
| `signature/gram.py` | `grams`: the normalized kernel matrices of groups of paths. |
| `signature/solver.py` | `pair_kernels`: pySigLib's solver on pairs of paths, chunked by grid size. |

## Contracts

- Every per-prefix input holds `K + 1` rows: the samples, then the observed suffix last.
- Defining a `Metric` subclass with a `name` registers it; `pseval.metrics` imports every `families` module, so the registry is full whenever the package is imported.
- `Family` declaration order, then definition order within a family module, is the scores column order. A new metric is one `Metric` subclass in its family's module, with `proper = True` only if it is a fair scoring rule, and it changes the scores schema.
- Models are ranked only on `metric_names(proper=True)`, lower is better. Every other column is a diagnostic.
- No column holds an improper score: no averaged point error, and no inter-event time metric aligned by position. Times are scored jointly with activities, by the signature kernel.
- A metric's `compute` returns one value from one prefix's inputs. Values several metrics of a family share are unpacked by a private helper of its module.
- Metrics trust their forecasts, which have at least two samples, so no metric guards smaller counts.
- Metrics work on vocabulary codes, never on names.
- Score batches, not single prefixes: `MetricInputs.of_batch` makes one Declare call and one kernel call per batch. Embedding and gathering run on flat arrays, with no Python loop over events, and stay bitwise equal to a per-suffix `np.cumsum`.
- The PIT noise is seeded from the prefix alone, so a score never depends on its batch or worker.
- The signature kernel runs in float64 on the device the caller passes: a long suffix's kernel with itself overflows float32. Only the embedding's time scale is fitted.
