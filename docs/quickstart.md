# Quickstart

pseval evaluates a model that samples possible continuations of a running process case. You
train the model on a task's train and validation splits; pseval then asks it for samples on
every scored test prefix and scores them. This page walks through that workflow once, end to end.

## Install

```bash
uv add git+https://github.com/davide-dona/pseval@v1.0.0
```

Scoring computes a signature kernel on a CUDA device by default. `validate` and `score` take a
`device` argument, and `device='cpu'` also works, only slower.

## Evaluate a model

The workflow is the same for a task of the pseval benchmark and for one you built yourself;
only the line that opens the task differs.

```python
import pseval

task = pseval.Task.from_hub('sepsis')
# or, for a task you built: pseval.Task.from_directory('tasks/mylog')

model = train(task.train, task.validation)  # yours
print(pseval.validate(model, task).overall['signature_kernel_score'])

generations = pseval.generate(
    model=model,
    task=task,
    path='generations.parquet',
    model_name='mine',
)
scores = pseval.Scores.read(pseval.score(generations, task, path='scores.parquet'))
print(scores.summary().overall)
```

Each step does one thing:

1. `pseval.validate` scores the model on the validation split, so you can compare candidate
   models without touching test. Which metric selects the model is your choice.
2. `pseval.generate` asks the model for samples on every scored test prefix and writes them to a
   generations file, which `pseval.GenerationsReader` reads back.
3. `pseval.score` scores the generations file against the observed test suffixes and writes a
   scores file.
4. `scores.summary()` averages every metric over the scored prefixes, and `scores.frame` holds
   one row per prefix, with its prefix and suffix lengths, for any other breakdown.

Lower is better on every proper score; [Metrics](metrics/index.md) explains what each one
measures. To report a baseline beside your model, run the same steps with one of
`pseval.baselines` (see [Models](models.md#baselines)).

## Next

- [Models](models.md): what `sample` receives and must return.
- [Metrics](metrics/index.md): what each score measures and which ones rank models.
- [Tasks](tasks.md): the tasks of the pseval benchmark and what a task holds.
- [Custom tasks](custom-tasks.md): building a task from your own log.
- [Protocol](protocol.md): how a log becomes train, validation, and test.
