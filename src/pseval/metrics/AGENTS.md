# Metrics Guide

Metrics score each forecast of a given prefix, represented by its samples, against the single
observed suffix. `Scorer` scores batches of a split's `Forecast`s in memory, joining each with its
prefix's activities and observed suffix as a `Pairing`; file handling belongs to `generation` and
`scoring`. In shape comments, `K` counts a prefix's samples.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | `Scorer`: the vocabulary, Declare models, and kernel fitted on train, save, load, and batch scoring. |
| `vocabulary.py` | `Vocabulary` and `UNK`: the train activities, their kernel axes, and the mapping of any other name. |
| `metric.py` | `Metric` and `MetricFamily`: a scores column and the definition function computing a family of them. |
| `catalog.py` | `FAMILIES`, and `METRIC_NAMES` and `PROPER_METRIC_NAMES` derived from it. |
| `inputs.py` | `Pairing`, and `MetricInputs`: a pairing and the values its metrics share. |
| `definitions/` | One module per metric family: its function, mapping `MetricInputs` to its columns, and its `FAMILY`. |
| `functions/` | Pure numeric helpers: scoring rules and randomized PIT. |
| `signature.py` | `SignatureKernel`: path embedding, train calibration, and batched Gram matrices. |

## Contracts

- `FAMILIES` order, then each family's `metrics` order, is the scores file column order. Adding a
  metric means a `Metric` in one `FAMILY`, marked `proper` only for a fair scoring rule, and an
  entry in its definition function; it changes the scores schema, so older scores files stop
  loading.
- `Scorer.score` trusts forecasts that `pseval.model.forecast_batches` admitted, only with at
  least two samples, so neither definitions nor helpers guard smaller sample counts.
- A `definitions/` function unpacks its inputs and converts units at the top, names only values
  that several columns use, and returns one expression per column in its `FAMILY` order.
- `PROPER_METRIC_NAMES` are the fair scoring rules models are ranked on, lower is better. Every other
  column is a diagnostic and never ranks.
- `MetricInputs.of_batch` makes one call per Declare checker, hard and soft, and one signature
  kernel call per batch, for the joint and activity paths together, since each has a fixed cost
  per call. Score batches, not single
  prefixes.
- The vocabulary is fitted on train and stored in `scorer.json`; models never see it. The scorer
  maps every activity outside it to `UNK` on all sides, the prefix, the observed suffix, and each
  sample, so a sampled unseen name scores like an observed one and the kernel axes stay fixed.
- The hard Declare model is mined at the spec's thresholds and only decides full conformance.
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
  scale is fitted. pySigLib's polynomial solver computes it on the current CUDA device, in
  float64, since the kernel of a long suffix with itself exceeds the float32 range. Pairs of
  paths with different lengths share a solver call by repeating each path's last point.
