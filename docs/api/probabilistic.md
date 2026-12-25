# `suffixeval.probabilistic`

Evaluates a model that samples `K` suffixes per prefix. The names it shares with
[`suffixeval.point`](point.md) play the same role there. `Task`, `Prefix`, `PrefixRef`,
`PredictedSuffix`, `Score`, `Summary`, and `Provenance` come from [`suffixeval`](suffixeval.md).

## `SuffixModel`

A runtime-checkable protocol for type annotations and `isinstance` checks; a model need not
subclass it. See [Models](../concepts/models.md#the-sample-method).

```python
def sample(self, prefixes: Sequence[Prefix], num_samples: int) -> list[Forecast]: ...
```

Forecast `i` answers `prefixes[i]`, named by `PrefixRef.of(prefixes[i])`, with `num_samples`
samples.

## `Forecast`

A frozen dataclass: a model's samples for one prefix. See
[Models](../concepts/models.md#building-a-forecast).

```python
Forecast(
    prefix_ref: PrefixRef,
    suffixes: Sequence[PredictedSuffix],
)
Forecast.from_padded(
    prefix_ref: PrefixRef,
    activities: np.ndarray,
    inter_event_minutes: np.ndarray,
    lengths: np.ndarray,
) -> Forecast
```

The constructor takes separately built samples. `from_padded` takes `[K, L]` padded activity
names and minutes and `[K]` lengths, and raises `ValueError` if the shapes disagree or a length
lies outside `[0, L]`.

| Member | Type | Holds |
| --- | --- | --- |
| `prefix_ref` | `PrefixRef` | The prefix the samples continue. |
| `suffixes` | `tuple[PredictedSuffix, ...]` | The `K` samples, in order. |
| `lengths` | `np.ndarray` | `[K]` int64: how many events each sample holds. |

`len(forecast)` is the number of samples, `forecast[k]` returns sample `k`, and iterating a
forecast yields its samples in order.

## `validate`

```python
validate(
    model: SuffixModel,
    task: Task,
    *,
    max_prefixes: int | None = None,
    seed: int = 0,
    num_samples: int = 32,
    batch_size: int = 256,
    score_batch_size: int = 256,
    device: str | torch.device = 'cuda',
) -> Summary
```

Scores `model` on the scored validation prefixes and returns each metric's mean: every prefix, or
`max_prefixes` of them drawn at random from `seed`, the same ones on every call. Raises `ValueError`
if `max_prefixes` is below 1, if `num_samples` is below 1, or the model returns a forecast for
another prefix, with another sample count, with a sample longer than `task.max_suffix_length`, or
with a sample whose times are not one finite, non-negative time per activity, or if
`score_batch_size` is below 1. See [Select on validation](../usage/select-on-validation.md).

## `generate`

```python
generate(
    model: SuffixModel,
    task: Task,
    path: str | Path,
    *,
    model_name: str,
    num_samples: int = 100,
    batch_size: int = 256,
) -> Path
```

Samples suffixes for every scored test prefix and writes the generations file to `path`, which it
returns. `model_name` is stored in the file's provenance. Raises `ValueError` on the same
conditions as `validate`, leaving any earlier file at `path` as it was. See
[Evaluate a model](../usage/evaluate-a-model.md).

## `score`

```python
score(
    generations: str | Path,
    task: Task,
    path: str | Path,
    *,
    score_batch_size: int = 256,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> Path
```

Scores the generations file against the observed test suffixes and writes the scores file to
`path`, which it returns. `score_batch_size` is the number of forecasts per signature kernel
solve, and `workers` the number of scoring processes, one per CPU up to 8 when `None`. Raises
`ValueError` if the generations come from another task or `score_batch_size` is below 1, leaving
any earlier file at `path` as it was. See [Configure runs](../usage/configure-runs.md).

## `GenerationsReader`

A generations file, open for reading in batches of forecasts. Use it as a context manager. See
[Save and load results](../usage/save-and-load-results.md#the-generations-file).

```python
GenerationsReader(path: str | Path)
```

Raises `ValueError` if the file is not a probabilistic generations file or holds no suffixeval
provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the file comes from. |
| `num_prefixes` | `int` | How many prefixes the file answers. |
| `batches(batch_size)` | `Iterator[list[Forecast]]` | The forecasts of the file, in file order, at most `batch_size` per list. |
| `read()` | `list[Forecast]` | Every forecast of the file, in file order. |

## `ScoresReader`

A scores file, open for reading in batches of scores, like a `GenerationsReader`. Use it as a
context manager. See [Save and load results](../usage/save-and-load-results.md#the-scores-file).

```python
ScoresReader(path: str | Path)
```

Raises `ValueError` if the file is not a probabilistic scores file or holds no suffixeval
provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the scores come from. |
| `num_prefixes` | `int` | How many prefixes the file scores. |
| `batches(batch_size)` | `Iterator[list[Score]]` | The scores of the file, in file order, at most `batch_size` per list. |
| `read()` | `list[Score]` | Every score of the file, in file order. |
