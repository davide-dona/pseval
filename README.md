# suffixeval

A shared evaluation framework for suffix prediction models, point and probabilistic, built for reproducible research and fair model comparisons.

## What is suffix prediction?

Suffix prediction forecasts how a running case of a process continues: its remaining sequence of events, the suffix.

**Point suffix prediction** returns a single suffix, such as the most likely one. In domains like healthcare, finance, and manufacturing, however, identical prefixes often branch into genuinely different outcomes, for instance, a loan application may be approved automatically or routed to manual review.

Rather than committing to a single suffix, **probabilistic suffix prediction** models a probability distribution over all possible futures.

## Why suffixeval?

`suffixeval` owns everything between a trained model and a reported number. Researchers can focus on model design, while we take care of the rest.

- **Ready-made and custom tasks:** Ten tasks from public event logs, filtered and split, ready to use. Any log of your own can also easily become a task under the same protocol.
- **Easy-to-use interface:** Simply define a model with a `predict` method (point) or a `sample` method (probabilistic), using the framework you like. Suffixeval handles the validation, generation, and scoring for you.
- **Fair comparisons:** Every model is scored on the same prefixes, probabilistic models with proper scoring rules and point models with the standard metrics of the literature. Reported numbers are therefore comparable across models and papers.
- **No leakage:** Splits are out of time, everything a task fits comes from train alone, and a model never sees past the end of a prefix.

## Installation

suffixeval needs Python 3.13 or later:

```bash
pip install git+https://github.com/davide-dona/suffixeval@v1.0.0
# or: uv add git+https://github.com/davide-dona/suffixeval@v1.0.0
```

## Usage

An evaluation has four steps: write a model, train and select it on the train and validation
splits of a task, generate suffixes for the test prefixes, and score them.

The steps are the same in both settings, through `suffixeval.probabilistic` or `suffixeval.point`. This
example evaluates a probabilistic model; see
[Evaluate a point model](docs/usage/evaluate-a-point-model.md) for the other setting.

### Write a model

A model is any object with a `sample` method; it does not subclass anything. suffixeval hands it a
batch of observed prefixes and expects `num_samples` sampled suffixes for each:

```python
from collections.abc import Sequence

import suffixeval
from suffixeval import probabilistic


class MyModel:
    def sample(
        self, prefixes: Sequence[suffixeval.Prefix], num_samples: int
    ) -> list[probabilistic.Forecast]:
        # One Forecast per prefix, in batch order, named by suffixeval.PrefixRef.of(prefix).
        ...
```

[Models](docs/concepts/models.md) explains what a batch holds and how to build a `Forecast`.

### Open a task and train

```python
task = suffixeval.Task.from_hub('sepsis')
# or, for a task you built: suffixeval.Task.from_directory('tasks/mylog')
model = train(task.train, task.validation)  # yours
```

The test split is never handed to a model whole.

### Generate on test

```python
generations = probabilistic.generate(
    model=model, task=task, path='generations.parquet', model_name='mine'
)
```

`probabilistic.generate` asks the model for samples on every scored test prefix and writes them to a
generations file, which `probabilistic.GenerationsReader` reads back.

### Score on test

```python
probabilistic.score(generations, task, path='scores.parquet')

with probabilistic.ScoresReader('scores.parquet') as reader:
    summary = suffixeval.Summary.of(reader.read())
print(summary.overall)
```

`probabilistic.score` scores the generations against the observed test suffixes and writes a scores
file, which `probabilistic.ScoresReader` reads back as one `suffixeval.Score` per prefix, its metrics by
name. `suffixeval.Summary.of` averages every metric over the scored prefixes, and the file is a plain
Parquet table, one row per prefix, for any other breakdown.

Lower is better on every proper score, and `joint/kernel_score` is the headline one (see
[Metrics](docs/concepts/metrics/index.md)). The models in `suffixeval.baselines` are evaluated exactly like
yours, so you can report them beside it.

## Benchmark tasks

| Task | Event log |
| --- | --- |
| `sepsis` | Sepsis Cases: patient pathways in a Dutch hospital. |
| `bpic12` | BPI Challenge 2012: loan applications at a Dutch bank. |
| `bpic17` | BPI Challenge 2017: loan applications at a Dutch bank. |
| `bpic19` | BPI Challenge 2019: purchase orders at a multinational company. |
| `sp2020` | SP2020: device repairs at a home appliances vendor. |
| `bpic20_domestic` | BPI Challenge 2020, Domestic Declarations: expense claims for domestic trips at a university. |
| `bpic20_permit` | BPI Challenge 2020, Travel Permit Data: travel permits at a university, with the claims that follow them. |
| `hospital_billing` | Hospital Billing: billing of medical services at a regional hospital. |
| `traffic_fines` | Road Traffic Fine Management Process: road traffic fines, from creation to payment or credit collection. |
| `helpdesk` | Helpdesk: tickets at the help desk of an Italian software company. |

Each task keeps the license of its event log, listed on the
[dataset card](https://huggingface.co/datasets/446f6e6e79/suffixeval).

You can build a task in the same format from your own log (see
[Build a custom task](docs/usage/build-a-custom-task.md)).

## Documentation

- [Installation](docs/installation.md): requirements, the GPU, and how tasks are downloaded.
- [Concepts](docs/concepts/index.md): tasks, the protocol, models, scoring, and
  [metrics](docs/concepts/metrics/index.md).
- Usage guides:
  [evaluate a probabilistic model](docs/usage/evaluate-a-model.md),
  [evaluate a point model](docs/usage/evaluate-a-point-model.md),
  [select on validation](docs/usage/select-on-validation.md),
  [compare with baselines](docs/usage/compare-with-baselines.md),
  [build a custom task](docs/usage/build-a-custom-task.md),
  [save and load results](docs/usage/save-and-load-results.md),
  [check calibration](docs/usage/check-calibration.md),
  [configure runs](docs/usage/configure-runs.md).
- [API reference](docs/api/index.md): every public class and function, with its arguments and
  return type.

## License

suffixeval is released under the [Apache License 2.0](LICENSE).
