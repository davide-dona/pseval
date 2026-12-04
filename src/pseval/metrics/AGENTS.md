# Metrics Guide

Metrics score each forecast of a given prefix, represented by its samples, against the single
observed suffix. `Scorer` scores batches of a split's `Forecast`s in memory, joining each with its
prefix's activities and observed suffix as a `Pairing`, and returns scores-file rows: the prefix
keys, the observed suffix length, then every metric. File handling belongs to `generation` and
`scoring`. In shape comments, `K` counts a prefix's samples. Every per-prefix input holds `K + 1`
rows, the samples then the observed suffix last.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | `Scorer`: the vocabulary, Declare models, and kernel fitted on train, save, load, and batch scoring into scores rows. |
| `vocabulary.py` | `Vocabulary` and `UNK`: the train activities and `encode`, which codes names by their vocabulary index and any other name as `UNK`. |
| `metric.py` | `Metric` and `MetricFamily`: a scores column and the definition function computing a family of them. |
| `catalog.py` | `FAMILIES`, and `METRIC_NAMES` and `PROPER_METRIC_NAMES` derived from it. |
| `inputs.py` | `Pairing`, a prefix and its `K + 1` suffixes in vocabulary codes and flat arrays, and `MetricInputs`: a pairing and the values its metrics share. |
| `definitions/` | One module per metric family: its function, mapping `MetricInputs` to a tuple of its column values in `FAMILY` order, and its `FAMILY`, the only place a column is named. |
| `functions/` | Pure numeric helpers: scoring rules, randomized PIT, and the signature kernel solver, `pair_kernels`. |
| `signature.py` | `SignatureKernel` and `Paths`: train calibration, vectorized path embedding, and batched Gram matrices from `pair_kernels`. |

## Contracts

- `FAMILIES` order, then each family's `metrics` order, is the scores file column order. Adding a
  metric means a `Metric` in one `FAMILY`, marked `proper` only for a fair scoring rule, and an
  entry in its definition function; it changes the scores schema, so older scores files stop
  loading.
- `Scorer.score` trusts forecasts that `pseval.model.sampling.forecast_batches` admitted, only
  with at least two samples, so neither definitions nor helpers guard smaller sample counts.
- A `definitions/` function unpacks its inputs and converts units at the top, names only values
  that several columns use, and returns one expression per column in its `FAMILY` order.
- `PROPER_METRIC_NAMES` are the fair scoring rules models are ranked on, lower is better. Every other
  column is a diagnostic and never ranks.
- `MetricInputs.of_batch` makes one call per Declare checker, hard and soft, and one signature
  kernel call per batch, for the joint and activity paths together, since each has a fixed cost
  per call. Score batches, not single prefixes.
- Scoring works on vocabulary codes, never on names. `Scorer` encodes each forecast's names once,
  and `of_batch` hands both checkers one `declarray.Traces`, the completed traces in codes with
  the vocabulary as their alphabet, so no checker hashes a name.
- Embedding, deduplication, and gathering run over the batch's flat arrays, with no Python loop
  over events. Identical suffixes within a prefix are detected on their raw codes and minutes,
  each embedded and solved once. The vectorized embedding sums each path's times along its own
  row, so every path is bitwise the one a per-suffix `np.cumsum` builds.
- The vocabulary is fitted on train and stored in `scorer.json`; models never see it. The scorer
  codes every activity outside it as `UNK` on all sides, the prefix, the observed suffix, and each
  sample, so a sampled unseen name scores like an observed one. A code is a kernel axis, so the
  axes stay fixed.
- The hard Declare model is mined at the protocol's thresholds and only decides full conformance.
  The soft model holds every rule some train trace witnesses, hard rules included, at
  confidence 0; the support score forecasts each rule's non-vacuous satisfaction per prefix.
  Rules the prefix already decides are scored too: every sample agrees with the observation on
  them, so their fair Brier score is exactly 0.
- Compute CRPS and its spread from gaps between sorted samples with nonnegative weights. Never as
  accuracy minus spread, which cancels catastrophically under extreme samples.
- Inter-event times have no metric of their own, since aligning samples by position to the observed
  suffix is not proper. The signature kernel score covers activities and times jointly, and the
  activity kernel score the activities alone, through the same kernel on their counting paths.
- Averaged point errors, such as the mean distance or signed error of the samples to the
  observation, are improper and reward collapse onto the most frequent suffix. No column holds
  one. A score's error term is left out too, since it is the score plus its spread.
- The PIT noise is seeded from the prefix alone, so a score never depends on the batch or the
  worker that computed it.
- The signature kernel has the linear static kernel and the fixed `PATH_SCALE`; only the time
  scale is fitted. pySigLib's polynomial solver computes it on the device the caller passes,
  never stored with the calibration, in float64, since the kernel of a long suffix with itself exceeds the float32 range. Pairs of
  paths with different lengths share a solver call by repeating each path's last point.
