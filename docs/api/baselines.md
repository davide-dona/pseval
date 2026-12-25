# `suffixeval.baselines`

Probabilistic baseline models to report beside your own. Both satisfy
`suffixeval.probabilistic.SuffixModel`, read the task's train split when built, and draw every
sample from a generator seeded by `seed`. [Models](../concepts/models.md#baselines) explains what
each one samples, and [Compare with baselines](../usage/compare-with-baselines.md) shows how to
evaluate them.

## `Unconditional`

```python
Unconditional(task: Task, *, seed: int)
```

Samples the observed suffix of a train prefix drawn uniformly from all of them, ignoring the
prefix it forecasts.

## `BackoffMatching`

```python
BackoffMatching(task: Task, *, min_matches: int, seed: int)
```

Samples the observed suffix of a train prefix whose last `k` activities equal the forecast
prefix's last `k`, with `k` as large as at least `min_matches` train prefixes allow. Raises
`ValueError` if `min_matches` is below 1.
