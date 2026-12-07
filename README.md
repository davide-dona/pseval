# pseval

A shared evaluation framework for probabilistic suffix prediction models, built for reproducible research and fair model comparisons.

## What is probabilistic suffix prediction?

Traditional predictive process monitoring predicts a single point estimate of the future, such as the most likely remaining sequence of events (suffix). In domains like healthcare, finance, and manufacturing, however, identical prefixes often branch into genuinely different outcomes, for instance, a loan application may be approved automatically or routed to manual review.

Rather than committing to a single suffix, probabilistic suffix prediction models a probability distribution over all possible futures.

## Why pseval?

`pseval` owns everything between a trained model and a reported number. Researchers can focus on model design, while we take care of the rest.

- **Ready-made and custom tasks:** Four public event logs, filtered and split, ready to use. Any log of your own can also easily become a task under the same protocol.
- **Easy-to-use interface:** Simply define a model with a `sample` method, using the framework you like. Pseval handles the validation, generation, and scoring for you.
- **Fair comparisons:** Every model is scored on the same prefixes with strictly proper scoring rules. Reported numbers are therefore comparable across models and papers.
- **No leakage:** Splits are out of time, everything a task fits comes from train alone, and a model never sees past the end of a prefix.

## Installation

pseval needs Python 3.13 or later:

```bash
pip install git+https://github.com/davide-dona/pseval@v1.0.0
# or: uv add git+https://github.com/davide-dona/pseval@v1.0.0
```

## Usage

An evaluation has four steps: write a model, train and select it on the train and validation
splits of a task, sample suffixes for the test prefixes, and score them.

### Write a model

A model is any object with a `sample` method; it does not subclass anything. pseval hands it a
batch of observed prefixes and expects `num_samples` sampled suffixes for each:

```python
import pseval


class MyModel:
    def sample(self, prefixes: pseval.PrefixBatch, num_samples: int) -> list[pseval.Forecast]:
        ...  # one Forecast per prefix, in batch order
```

[Models](docs/models.md) explains what a batch holds and how to build a `Forecast`.

### Open a task and train

```python
task = pseval.Task.from_hub('sepsis')
model = train(task.train, task.validation)  # yours
```

The test split is never handed to a model whole.

### Select on validation

```python
summary = pseval.validate(model, task)
```

`pseval.validate` scores a model on validation, so you can compare candidates without touching
test.

### Generate and score on test

```python
generations = pseval.generate(
    model=model, task=task, path='generations.parquet', model_name='mine'
)
scores = pseval.Scores.read(pseval.score(generations, task, path='scores.parquet'))
print(scores.summary().overall['signature_kernel_score'])
```

Lower is better on every proper score, and `signature_kernel_score` is the headline one (see
[Metrics](docs/metrics/index.md)). The models in `pseval.baselines` are evaluated exactly like
yours, so you can report them beside it.

## Benchmark tasks

| Task | Event log |
| --- | --- |
| `sepsis` | Sepsis Cases: patient pathways in a Dutch hospital. |
| `bpic12` | BPI Challenge 2012: loan applications at a Dutch bank. |
| `bpic17` | BPI Challenge 2017: loan applications at a Dutch bank. |
| `bpic19` | BPI Challenge 2019: purchase orders at a multinational company. |

You can build a task in the same format from your own log (see
[Custom tasks](docs/custom-tasks.md)).

## Documentation

- [Quickstart](docs/quickstart.md): evaluate a model end to end.
- [Models](docs/models.md): what a model receives and must return, and the baselines.
- [Metrics](docs/metrics/index.md): what each score measures and which ones rank models.
- [Tasks](docs/tasks.md): the tasks of the pseval benchmark and what a task holds.
- [Custom tasks](docs/custom-tasks.md): build a task from your own log.
- [Protocol](docs/protocol.md): how a log becomes train, validation, and test.

## License

pseval is released under the [Apache License 2.0](LICENSE).
