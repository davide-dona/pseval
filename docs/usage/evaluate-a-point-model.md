# Evaluate a point model

This guide evaluates a model that predicts one suffix per prefix. It follows the same steps as
[Evaluate a probabilistic model](evaluate-a-model.md) on the same tasks, through
`suffixeval.point`.

## 1. Write a model

A model is any object with a `predict` method; it does not subclass anything. It receives a batch
of observed prefixes and returns one suffix for each:

```python
from collections.abc import Sequence

import suffixeval
from suffixeval import point


class MyModel:
    def predict(self, prefixes: Sequence[suffixeval.Prefix]) -> list[point.Prediction]:
        predictions = []
        for prefix in prefixes:
            activities, minutes = self.decode(prefix)  # yours
            predictions.append(
                point.Prediction(
                    prefix_ref=suffixeval.PrefixRef.of(prefix),
                    suffix=suffixeval.PredictedSuffix(
                        activities=activities, inter_event_minutes=minutes
                    ),
                )
            )
        return predictions
```

`minutes` holds the time before each activity, the first counted from the prefix's last event.
[Models](../concepts/models.md) explains what a prefix holds.

## 2. Open a task, train, and select

```python
task = suffixeval.Task.from_hub('sepsis')
model = train(task.train, task.validation)  # yours

summary = point.validate(model, task)
print(summary.overall['activity/dl_similarity'])
```

`point.validate` scores the model on the validation split in memory, so you can compare
candidates without touching test.

## 3. Generate and score on test

```python
generations = point.generate(model=model, task=task, path='generations.parquet', model_name='mine')
point.score(generations, task, path='scores.parquet')

with point.ScoresReader('scores.parquet') as reader:
    summary = suffixeval.Summary.of(reader.read())
print(summary.overall)
```

`summary.overall` holds the mean of each [point metric](../concepts/metrics/index.md#point-metrics).
Higher is better for `activity/dl_similarity`, and lower for the two absolute errors. Compare
`conformance/conforms` with `task.test_conformance`.

Point scoring runs on the CPU in one process, so these functions take no `device`, `workers`, or
`num_samples`.
