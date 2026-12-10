# Evaluate a model

This guide evaluates a model on one task end to end: write the model, train and select it, sample
on test, and score. The steps are the same for a published task and for one you built yourself;
only the line that opens the task differs.

## 1. Write a model

A model is any object with a `sample` method; it does not subclass anything. pseval hands it a
batch of observed prefixes and expects `num_samples` sampled suffixes for each:

```python
from collections.abc import Sequence

import pseval


class MyModel:
    def sample(self, prefixes: Sequence[pseval.Prefix], num_samples: int) -> list[pseval.Forecast]:
        # One Forecast per prefix, in batch order, named by pseval.PrefixRef.of(prefix).
        ...
```

[Models](../concepts/models.md) explains what a batch holds and how to build a `Forecast`.

## 2. Open a task and train

```python
task = pseval.Task.from_hub('sepsis')
# or, for a task you built: pseval.Task.from_directory('tasks/mylog')

model = train(task.train, task.validation)  # yours
```

Train however you like on `task.train`, and select among candidates with `pseval.validate` on
`task.validation` (see [Select on validation](select-on-validation.md)).

## 3. Generate on test

```python
generations = pseval.generate(model=model, task=task, path='generations.parquet', model_name='mine')
```

`pseval.generate` asks the model for samples on every scored test prefix, checks each forecast,
and writes them to a generations file. `model_name` is stored in the file's provenance and in that
of its scores.

## 4. Score on test

```python
pseval.score(generations, task, path='scores.parquet')

with pseval.ScoresReader('scores.parquet') as reader:
    summary = pseval.Summary.of(reader.read())
print(summary.overall)
```

`pseval.score` scores every forecast against its observed suffix and writes a scores file with
one score per test prefix. `pseval.Summary.of` averages every metric over those prefixes. Lower is
better on every proper score, and `signature_kernel_score` is the headline one (see
[Metrics](../concepts/metrics/index.md)).

## Next

- [Compare with baselines](compare-with-baselines.md): report the baselines beside your model.
- [Save and load results](save-and-load-results.md): read the generations and scores files back.
- [Configure runs](configure-runs.md): sample counts, batch size, workers, and device.
