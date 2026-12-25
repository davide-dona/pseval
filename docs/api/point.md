# `suffixeval.point`

Evaluates a model that predicts one suffix per prefix. The names it shares with
[`suffixeval.probabilistic`](probabilistic.md) play the same role there. `Task`, `Prefix`,
`PrefixRef`, `PredictedSuffix`, `Score`, `Summary`, and `Provenance` come from
[`suffixeval`](suffixeval.md). See [Evaluate a point model](../usage/evaluate-a-point-model.md).

## `SuffixModel`

A runtime-checkable protocol for type annotations and `isinstance` checks; a model need not
subclass it. See [Models](../concepts/models.md#the-predict-method).

```python
def predict(self, prefixes: Sequence[Prefix]) -> list[Prediction]: ...
```

Prediction `i` answers `prefixes[i]`, named by `PrefixRef.of(prefixes[i])`.

## `Prediction`

A frozen dataclass: the one suffix a model predicts for a prefix.

```python
Prediction(prefix_ref: PrefixRef, suffix: PredictedSuffix)
```

| Member | Type | Holds |
| --- | --- | --- |
| `prefix_ref` | `PrefixRef` | The prefix the suffix continues. |
| `suffix` | `PredictedSuffix` | The predicted suffix. |
| `suffixes` | `tuple[PredictedSuffix]` | Property: the predicted suffix alone, as a sequence. |

## `validate`

```python
validate(
    model: SuffixModel,
    task: Task,
    *,
    max_prefixes: int | None = None,
    seed: int = 0,
    batch_size: int = 256,
) -> Summary
```

Scores `model` on the scored validation prefixes and returns each metric's mean: every prefix, or
`max_prefixes` of them drawn at random from `seed`, the same ones on every call. Raises
`ValueError` if `max_prefixes` is below 1, or if the model returns a prediction for another
prefix, with a suffix longer than `task.max_suffix_length`, or with a suffix whose times are not
one finite, non-negative time per activity.

## `generate`

```python
generate(
    model: SuffixModel,
    task: Task,
    path: str | Path,
    *,
    model_name: str,
    batch_size: int = 256,
) -> Path
```

Predicts the suffix of every scored test prefix and writes the generations file to `path`, which
it returns. `model_name` is stored in the file's provenance. Raises `ValueError` on the same
predictions as `validate`, leaving any earlier file at `path` as it was.

## `score`

```python
score(generations: str | Path, task: Task, path: str | Path) -> Path
```

Scores the generations file against the observed test suffixes and writes the scores file to
`path`, which it returns. Raises `ValueError` if the file is not a point generations file or comes
from another task, leaving any earlier file at `path` as it was.

## `GenerationsReader`

A generations file, open for reading in batches of predictions. Use it as a context manager.

```python
GenerationsReader(path: str | Path)
```

Raises `ValueError` if the file is not a point generations file or holds no suffixeval provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the file comes from. |
| `num_prefixes` | `int` | How many prefixes the file answers. |
| `batches(batch_size)` | `Iterator[list[Prediction]]` | The predictions of the file, in file order, at most `batch_size` per list. |
| `read()` | `list[Prediction]` | Every prediction of the file, in file order. |

## `ScoresReader`

A scores file, open for reading in batches of scores. Use it as a context manager.

```python
ScoresReader(path: str | Path)
```

Raises `ValueError` if the file is not a point scores file or holds no suffixeval provenance. Its
members are those of `GenerationsReader`, over `Score` instead of `Prediction`.
