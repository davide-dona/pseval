# `pseval`

The main entry point. Names are grouped by what you use them for: open a task, read its logs,
write a model, evaluate it, and read the results. Every path argument takes a `str` or a
`pathlib.Path`.

- Tasks: [`Task`](#task), [`Recipe`](#recipe), [`Source`](#source), [`Protocol`](#protocol),
  [`Vocabulary`](#vocabulary), [`Statistics`](#statistics)
- Logs: [`Log`](#log), [`Case`](#case), [`Prefix`](#prefix), [`PrefixRef`](#prefixref),
  [`Suffix`](#suffix)
- Models: [`SuffixModel`](#suffixmodel), [`Forecast`](#forecast),
  [`PredictedSuffix`](#predictedsuffix)
- Evaluation: [`validate`](#validate), [`generate`](#generate), [`score`](#score),
  [`Score`](#score-1), [`Summary`](#summary)
- Results: [`GenerationsReader`](#generationsreader), [`ScoresReader`](#scoresreader),
  [`Provenance`](#provenance)

## Tasks

### `Task`

One task: its splits, its recipe, and the state fitted on its train split. See
[Tasks](../concepts/tasks.md).

```python
Task.from_hub(name: str) -> Task
Task.from_directory(directory: str | Path) -> Task
Task.build(recipe: Recipe, *, log_path: str | Path, directory: str | Path) -> Task
```

| Method | Does |
| --- | --- |
| `from_hub` | Opens a published task by name, such as `'sepsis'`, downloading it into the Hugging Face cache if needed. Raises `ValueError` if no task has that name. |
| `from_directory` | Opens a task directory on disk. |
| `build` | Reads the CSV log at `log_path`, filters and splits it, fits the train state, and writes the task to `directory`. Raises `FileExistsError` if `directory` exists, and `ValueError` if the log does not match `recipe.source` or train holds an activity named `UNK`. See [Build a custom task](../usage/build-a-custom-task.md). |

| Property | Type | Holds |
| --- | --- | --- |
| `train` | `Log` | The train split. |
| `validation` | `Log` | The validation split. |
| `recipe` | `Recipe` | The recipe the task was built from. |
| `vocabulary` | `Vocabulary` | The train activities and `UNK`. |
| `max_suffix_length` | `int` | The most events a sample may hold: the longest suffix of a train case. |
| `validation_conformance` | `float` | The share of scored validation prefixes whose case fully conforms to the Declare model mined on train. See [Conformance](../concepts/metrics/conformance.md#the-observed-reference). |
| `test_conformance` | `float` | The same share over the scored test prefixes. |
| `statistics` | `Statistics` | The statistics of the log. Raises `FileNotFoundError` on a task built before tasks held them. |
| `digest` | `str` | A hash of every file of the task except its statistics. Results are comparable only on equal digests. |

The test split has no property: a model sees test prefixes only through `generate`. `test_conformance` is one number over the whole split, never a case.

### `Recipe`

A frozen dataclass: everything a task is built from. See
[Build a custom task](../usage/build-a-custom-task.md#write-a-recipe).

```python
Recipe(name: str, source: Source, protocol: Protocol)
recipe.save(path: str | Path) -> None
Recipe.load(path: str | Path) -> Recipe
```

`save` writes the recipe as JSON, every field included. `load` reads it back and raises
`KeyError` or `TypeError` if the file misses a field or names an unknown one.

### `Source`

A frozen dataclass: how to read the original log, a CSV file with one row per event. Every field
is required.

```python
Source(
    separator: str,
    case_column: str,
    activity_column: str,
    resource_column: str,
    timestamp_column: str,
    text_columns: tuple[str, ...],
    case_columns: tuple[str, ...],
)
```

[Build a custom task](../usage/build-a-custom-task.md#write-a-recipe) explains each field.

### `Protocol`

A frozen dataclass: the constants that turn a log into a task. Every field is required.

```python
Protocol(
    validation_fraction: float,
    test_fraction: float,
    max_length_percentile: float,
    max_duration_percentile: float,
    declare_min_support: float,
    declare_min_confidence: float,
    declare_max_cardinality: int,
)
```

[Protocol](../concepts/protocol.md) explains each field and gives the values of the pseval
protocol.

### `Vocabulary`

A frozen dataclass: the activity names scoring tells apart, read off the train split. See
[Models](../concepts/models.md#activities-unseen-in-train).

| Member | Type | Holds |
| --- | --- | --- |
| `names` | `tuple[str, ...]` | The train activities, sorted, then `UNK`. |
| `encode(names)` | `np.ndarray -> np.ndarray` | Maps `[N]` activity names to their `[N]` int64 positions in `names`, any other name to the position of `UNK`. |

### `Statistics`

A frozen dataclass: the size of a task's log and how differently its cases continue after the
same prefix. [Tasks](../concepts/tasks.md#statistics) defines each field.

| Field | Type |
| --- | --- |
| `num_original_cases`, `num_cases`, `num_events`, `num_variants`, `num_activities`, `num_test_prefixes` | `int` |
| `mean_case_length`, `std_case_length`, `shared_prefix_rate` | `float` |
| `suffix_divergence`, `suffix_distance` | `float \| None` |

## Logs

### `Log`

A split: its cases and the prefixes scored on it. See
[Models](../concepts/models.md#what-a-model-reads).

| Member | Returns |
| --- | --- |
| `cases` | `tuple[Case, ...]`, the cases in order of case start. |
| `len(log)` | `int`, the number of cases. |
| `scored_prefix_lengths` | `Mapping[str, range]`: the lengths of each case's scored prefixes, by case id, in log order. A range is empty when its case scores no prefix. |
| `prefix_refs()` | `list[PrefixRef]`: the scored prefixes, in log order. |
| `prefix(prefix_ref)` | `Prefix`: the given prefix of this log, nothing past its last event. |
| `suffix(prefix_ref)` | `Suffix`: the observed events of the prefix's case after it. |

### `Case`

A frozen dataclass: one case and its events, in time order. `len(case)` is its number of events.

| Member | Type | Holds |
| --- | --- | --- |
| `case_id` | `str` | The case's id, unique within its log. |
| `timestamps` | `np.ndarray` | `[L]` the time of each event, as naive UTC `datetime64[ns]`. |
| `activities` | `np.ndarray` | `[L]` the activity name of each event. |
| `resources` | `np.ndarray` | `[L]` the resource of each event, None where the original log gives none. |
| `inter_event_minutes` | `np.ndarray` | Property: `[L]` float64 minutes before each event, zero at the first, derived from `timestamps`. |
| `start`, `stop` | `np.datetime64` | Properties: the time of the case's first and last event. |
| `attributes` | `Mapping[str, Any]` | The recipe's case columns, by name. |
| `event_attributes` | `Mapping[str, np.ndarray]` | Every other column of the original log by name, each `[L]`. |

Every array is read-only.
| `prefix(length)` | `Prefix` | The first `length` events, copied, with the case's id and attributes. |
| `suffix(length)` | `Suffix` | The events after the first `length`. |

### `Prefix`

Another name for `Case`: the first events of a case, everything a model may see when it continues
it. A model receives prefixes in `SuffixModel.sample`.

### `PrefixRef`

A frozen dataclass naming one prefix without holding its events: the first `length` events of
case `case_id`. `PrefixRef.of(prefix)` names a `Prefix`.

| Field | Type |
| --- | --- |
| `case_id` | `str` |
| `length` | `int` |

### `Suffix`

A frozen dataclass: one run of events after a prefix. `len(suffix)` is its number of events.

```python
Suffix(activities: Sequence[str] | np.ndarray, inter_event_minutes: Sequence[float] | np.ndarray)
```

`activities` holds the `[L]` activity names, and `inter_event_minutes` the `[L]` minutes before
each event, the first counted from the prefix's last event. `validate` and `generate` refuse a
sampled suffix whose two lengths differ or whose times are negative or not finite.

## Models

### `SuffixModel`

A runtime-checkable protocol for type annotations and `isinstance` checks; a model need not
subclass it. See [Models](../concepts/models.md#the-sample-method).

```python
def sample(self, prefixes: Sequence[Prefix], num_samples: int) -> list[Forecast]: ...
```

Forecast `i` answers `prefixes[i]`, named by `PrefixRef.of(prefixes[i])`, with `num_samples`
samples.

### `Forecast`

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

### `PredictedSuffix`

Another name for `Suffix`: a suffix sampled by a model rather than read from the log.

## Evaluation

### `validate`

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
`max_prefixes` of them drawn at random from `seed`, the same ones on every call. Raises
`ValueError` if `max_prefixes` is below 1, if `num_samples` is below 1, or the model returns a forecast for another prefix,
with another sample count, with a sample longer than `task.max_suffix_length`, or with a sample
whose times are not one finite, non-negative time per activity, or if `score_batch_size` is
below 1. See [Select on validation](../usage/select-on-validation.md).

### `generate`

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

### `score`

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

### `Score`

A frozen dataclass: every metric of a model's samples for one prefix, as a `Forecast` holds its
samples. See [Scoring](../concepts/scoring.md#one-score-per-prefix).

| Field | Type | Holds |
| --- | --- | --- |
| `prefix_ref` | `PrefixRef` | The prefix the scored samples continue. |
| `values` | `dict[str, float]` | The value of each metric, by its `group/metric` name (see [Metrics](../concepts/metrics/index.md#every-metric)). |

### `Summary`

A frozen dataclass: the equal-weight mean of every metric over a set of prefixes. See
[Scoring](../concepts/scoring.md#the-summary).

```python
Summary.of(scores: Iterable[Score]) -> Summary
```

`of` averages the scores of at least one prefix, each weighing the same.

| Field | Type | Holds |
| --- | --- | --- |
| `prefixes` | `int` | How many prefixes were summarized. |
| `overall` | `dict[str, float]` | The mean of each metric, by its `group/metric` name. |

## Results

### `GenerationsReader`

A generations file, open for reading in batches of forecasts. Use it as a context manager. See
[Save and load results](../usage/save-and-load-results.md#the-generations-file).

```python
GenerationsReader(path: str | Path)
```

Raises `ValueError` if the file is not a generations file or holds no pseval provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the file comes from. |
| `num_prefixes` | `int` | How many prefixes the file answers. |
| `batches(batch_size)` | `Iterator[list[Forecast]]` | The forecasts of the file, in file order, at most `batch_size` per list. |
| `read()` | `list[Forecast]` | Every forecast of the file, in file order. |

### `ScoresReader`

A scores file, open for reading in batches of scores, like a `GenerationsReader`. Use it as a
context manager. See [Save and load results](../usage/save-and-load-results.md#the-scores-file).

```python
ScoresReader(path: str | Path)
```

Raises `ValueError` if the file is not a scores file or holds no pseval provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the scores come from. |
| `num_prefixes` | `int` | How many prefixes the file scores. |
| `batches(batch_size)` | `Iterator[list[Score]]` | The scores of the file, in file order, at most `batch_size` per list. |
| `read()` | `list[Score]` | Every score of the file, in file order. |

### `Provenance`

A frozen dataclass: where a generations or scores file comes from. See
[Scoring](../concepts/scoring.md#comparable-results).

| Field | Type | Holds |
| --- | --- | --- |
| `model` | `str` | The model's name, as given to `generate`. |
| `task` | `str` | The digest of the task the file was produced on. |
| `generations` | `str \| None` | The digest of the generations file the scores were computed from, `None` for a generations file. |
