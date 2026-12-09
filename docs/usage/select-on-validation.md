# Select on validation

`pseval.validate` scores a model on the validation split, so you can compare candidate models
without touching test. It samples every scored validation prefix, scores the samples in memory,
and returns a `pseval.Summary`, without writing a file.

```python
summary = pseval.validate(model, task)
print(summary.prefixes, summary.overall['signature_kernel_score'])
```

`summary.overall` is a dictionary holding each metric's mean over the validation prefixes, by
metric name, and `summary.prefixes` counts those prefixes.

## Choose a selection metric

Which metric selects the model is your choice. Select on a proper score, since only proper scores
cannot be improved by forecasting a distribution the model does not believe (see
[Proper scores and diagnostics](../concepts/metrics/index.md#proper-scores-and-diagnostics)).
`signature_kernel_score` is the natural default, because it is the only proper score that compares
the activities and the times of a suffix together.

```python
from pseval import metrics

summaries = {name: pseval.validate(model, task) for name, model in candidates.items()}
best = min(summaries, key=lambda name: summaries[name].overall['signature_kernel_score'])
print({name: summaries[best].overall[name] for name in metrics.metric_names(proper=True)})
```

`metrics.metric_names(proper=True)` names every proper score, so the last line prints all the
scores that rank models.

Validation prefixes face shorter remaining times than test prefixes do, so a validation score
estimates the test score with a known bias (see [Protocol](../concepts/protocol.md#split)).
Compare candidates on it, and report the test score.

## Group metrics by family

`pseval.metrics.metric_names` names the metric columns of chosen families, so you can log each
family under its own prefix, here with Weights & Biases:

```python
import wandb
from pseval import metrics

summary = pseval.validate(model, task)
for family in metrics.Family:
    wandb.log(
        {
            f'{family}/{name}': summary.overall[name]
            for name in metrics.metric_names(families=[family])
        }
    )
```

`validate` draws 32 samples per prefix by default; [Configure runs](configure-runs.md) explains
this and its other options.
