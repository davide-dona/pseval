# Metrics Guide

Metrics score the `K` samples of a prefix against its observed suffix. `Scorer` scores batches of forecasts in memory and returns scores rows: files belong to `generation` and `scoring`.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | `Scorer`: the vocabulary, Declare model, and kernel fitted on train, and batch scoring. |
| `vocabulary.py` | `Vocabulary` and `UNK`. |
| `metric.py` | `Metric`, a scores column, and `MetricFamily`, the function computing a group of them. |
| `catalog.py` | `FAMILIES`, `METRIC_NAMES`, and `PROPER_METRIC_NAMES`. |
| `inputs.py` | `Pairing`, a prefix and its `K + 1` suffixes in codes, and `MetricInputs`, the values its metrics share. |
| `definitions/` | One module per metric family, with its `FAMILY`, the only place a column is named. |
| `functions/` | Pure numeric helpers: scoring rules, randomized PIT, and the signature kernel solver. |
| `signature.py` | `SignatureKernel` and `Paths`: calibration, path embedding, and Gram matrices. |

## Contracts

- Every per-prefix input holds `K + 1` rows: the samples, then the observed suffix last.
- `FAMILIES` order, then each family's order, is the scores column order. A new metric is a `Metric` in one `FAMILY`, marked `proper` only if it is a fair scoring rule, and it changes the scores schema.
- Models are ranked only on `PROPER_METRIC_NAMES`, lower is better. Every other column is a diagnostic.
- No column holds an improper score: no averaged point error, and no inter-event time metric aligned by position. Times are scored jointly with activities, by the signature kernel.
- A definition function unpacks its inputs at the top and returns one expression per column, in `FAMILY` order.
- `Scorer.score` trusts its forecasts, which have at least two samples, so no definition guards smaller counts.
- Scoring works on vocabulary codes, never on names. The vocabulary is fitted on train and never seen by a model: any other activity is `UNK`, in the prefix, the observed suffix, and the samples alike.
- Score batches, not single prefixes: `MetricInputs.of_batch` makes one Declare call and one kernel call per batch. Embedding and gathering run on flat arrays, with no Python loop over events, and stay bitwise equal to a per-suffix `np.cumsum`.
- The Declare model is mined on train and only decides full conformance.
- Compute CRPS from gaps between sorted samples, never as accuracy minus spread, which cancels catastrophically under extreme samples.
- The PIT noise is seeded from the prefix alone, so a score never depends on its batch or worker.
- The signature kernel runs in float64 on the device the caller passes: a long suffix's kernel with itself overflows float32. Only its time scale is fitted.
