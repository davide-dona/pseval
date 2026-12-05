# Quickstart

pseval evaluates a model that samples possible continuations of a running process case. You
train the model on a benchmark's train and validation splits; pseval then asks it for samples on
every scored test prefix and scores them. This page walks through that workflow once, end to end.

## Install

```bash
uv add git+https://github.com/davide-dona/pseval@v1.0.0
```

Scoring computes a signature kernel on a CUDA device by default. `validate` and `score` take a
`device` argument, and `device='cpu'` also works, only slower.

## Evaluate a model

The workflow is the same for a published benchmark and for one you built yourself; only the line
that opens the benchmark differs.

```python
import pseval

benchmark = pseval.Benchmark.from_hub('sepsis')
# or, for a benchmark you built: pseval.Benchmark.from_directory('benchmarks/mylog')

model = train(benchmark.train, benchmark.validation)  # yours
print(pseval.validate(model, benchmark).overall['signature_kernel_score'])

generations = pseval.generate(
    model=model,
    benchmark=benchmark,
    path='generations.parquet',
    model_name='mine',
)
scores = pseval.Scores.read(pseval.score(generations, benchmark, path='scores.parquet'))
print(scores.summary().overall)
```

Each step does one thing:

1. `pseval.validate` scores the model on the validation split, so you can compare candidate
   models without touching test. Which metric selects the model is your choice.
2. `pseval.generate` asks the model for samples on every scored test prefix and writes them to a
   generations file.
3. `pseval.score` scores the generations file against the observed test suffixes and writes a
   scores file.
4. `scores.summary()` averages every metric over the scored prefixes, and `scores.frame` holds
   one row per prefix, with its prefix and suffix lengths, for any other breakdown. Lower is better on every proper score. To report a baseline beside your
   model, run the same steps with one of `pseval.baselines` (see
   [Models](models.md#baselines)).

## Next

- [Models](models.md): what `sample` receives and must return.
- [Benchmarks](benchmarks.md): the published benchmarks and what a benchmark holds.
- [Custom benchmarks](custom-benchmarks.md): building a benchmark from your own log.
- [Protocol](protocol.md): how a log becomes train, validation, and test.
