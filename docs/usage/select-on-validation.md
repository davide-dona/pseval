# Select on validation

This guide selects a probabilistic model. `point.validate` works the same way for a point model,
with the [point metrics](../concepts/metrics/index.md#point-metrics).

`probabilistic.validate` scores a model on the validation split, so you can compare candidate models
without touching test. It samples every scored validation prefix, or a fixed random subset of
them (see [Configure runs](configure-runs.md#validation-prefixes)), scores the samples in memory,
and returns a `suffixeval.Summary`, without writing a file.

```python
summary = probabilistic.validate(model, task)
print(summary.prefixes, summary.overall['joint/kernel_score'])
```

`summary.overall` is a dictionary holding each metric's mean over the scored validation
prefixes, by metric name, and `summary.prefixes` counts those prefixes.

## Choose a selection metric

Which metric selects the model is your choice. Select on a ranking score, since ranking scores
are proper and cannot be improved by forecasting a distribution the model does not believe (see
[Proper scores and diagnostics](../concepts/metrics/index.md#proper-scores-and-diagnostics)).
`joint/kernel_score` is the natural default, because it is the only ranking score that compares
the activities and the times of a suffix together.

```python
ranking = [
    'joint/kernel_score',
    'activity/kernel_score',
    'suffix_length/crps',
    'remaining_time/crps_days',
]
summaries = {name: probabilistic.validate(model, task) for name, model in candidates.items()}
best = min(summaries, key=lambda name: summaries[name].overall['joint/kernel_score'])
print({name: summaries[best].overall[name] for name in ranking})
```

`ranking` lists every score that ranks models (see [Every
metric](../concepts/metrics/index.md#every-metric)), so the last line prints all of them.

Validation prefixes face shorter remaining times than test prefixes do, so a validation score
estimates the test score with a known bias (see [Protocol](../concepts/protocol.md#split)).
Compare candidates on it, and report the test score.

## Log to Weights & Biases

Every metric is named `group/metric`, so Weights & Biases groups a summary's metrics into one
section per group as it logs them:

```python
import wandb

summary = probabilistic.validate(model, task)
wandb.log(summary.overall)
```

The conformance sample rate reads against the observed rate of the same split, which the task
holds (see [Conformance](../concepts/metrics/probabilistic/conformance.md#the-observed-reference)):

```python
wandb.log({'conformance/observed_rate': task.validation_conformance})
```

`validate` draws 32 samples per prefix by default; [Configure runs](configure-runs.md) explains
this and its other options.
