# `pseval`

The main entry point. Names are grouped by what you use them for: open a task, read its logs,
write a model, evaluate it, and read the results. Every path argument takes a `str` or a
`pathlib.Path`.

- Tasks: [`Task`](#task), [`Recipe`](#recipe), [`Source`](#source), [`Protocol`](#protocol),
  [`Vocabulary`](#vocabulary)
- Logs: [`Log`](#log), [`PrefixRef`](#prefixref), [`PrefixBatch`](#prefixbatch)
- Models: [`SuffixModel`](#suffixmodel), [`Forecast`](#forecast), [`Suffix`](#suffix)
- Evaluation: [`validate`](#validate), [`generate`](#generate), [`score`](#score),
  [`Summary`](#summary)
- Results: [`GenerationsReader`](#generationsreader), [`Scores`](#scores),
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
| `digest` | `str` | A hash of every file of the task. Results are comparable only on equal digests. |

The test split has no property: a model sees test prefixes only through `generate`.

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

## Logs

### `Log`

A split: a table of cases, a table of events, and the prefixes scored on it. See
[Models](../concepts/models.md#what-a-model-reads) for the columns of each table.

| Method | Returns |
| --- | --- |
| `cases()` | `pd.DataFrame`, a copy of the cases, one row per case in order of case start. |
| `events()` | `pd.DataFrame`, a copy of the events, each case's rows consecutive and in time order. |
| `case_offsets()` | `[cases + 1]` int64 array: the row of `events()` where each case starts, then the past-the-end row. |
| `activities()` | `[events]` array: the activity name of every event. |
| `inter_event_minutes()` | `[events]` float64 array: the minutes before every event. |
| `shortest_prefix_lengths()` | `[cases]` int64 array: the length of each case's shortest scored prefix. |
| `longest_prefix_lengths()` | `[cases]` int64 array: the length of each case's longest scored prefix. |
| `prefix_refs()` | `list[PrefixRef]`: the scored prefixes, in log order. |
| `batch(prefix_refs)` | `PrefixBatch`: the events of the given prefixes of this log, nothing past each prefix's last. |
| `prefix_rows(prefix_refs)` | `(case_starts, suffix_starts, case_stops)`, each a `[prefixes]` int64 array: for each given prefix, the first row of its case, the first row of its observed suffix, and the past-the-end row of its case in `events()`. |
| `suffix_rows()` | `(starts, stops)`, each a `[prefixes]` int64 array: the first and past-the-end row in `events()` of the suffix of every scored prefix, in the order of `prefix_refs()`. |

### `PrefixRef`

A frozen dataclass naming one prefix without holding its events: the first `length` events of
case `case_id`.

| Field | Type |
| --- | --- |
| `case_id` | `str` |
| `length` | `int` |

### `PrefixBatch`

A frozen dataclass: the observed prefixes handed to a model's `sample`. `len(batch)` is the number
of prefixes, and `batch[i]` returns the events of prefix `i` as a DataFrame.

| Field | Type | Holds |
| --- | --- | --- |
| `prefix_refs` | `tuple[PrefixRef, ...]` | The prefixes, in the order the model must answer them. |
| `cases` | `pd.DataFrame` | The case row of each prefix, with the columns of `Log.cases()`. |
| `events` | `pd.DataFrame` | The events of every prefix, one prefix after another, with the columns of `Log.events()`. |
| `prefix_offsets` | `np.ndarray` | `[prefixes + 1]` int64: the row of `events` where each prefix starts, then the past-the-end row. |

## Models

### `SuffixModel`

A runtime-checkable protocol for type annotations and `isinstance` checks; a model need not
subclass it. See [Models](../concepts/models.md#the-sample-method).

```python
def sample(self, prefixes: PrefixBatch, num_samples: int) -> list[Forecast]: ...
```

Forecast `i` answers `prefixes.prefix_refs[i]` with `num_samples` samples.

### `Forecast`

A frozen dataclass: a model's samples for one prefix, every sample's events stored one after
another. See [Models](../concepts/models.md#building-a-forecast).

```python
Forecast.from_suffixes(
    prefix_ref: PrefixRef,
    suffixes: Sequence[Suffix],
    truncated: Sequence[bool] | np.ndarray | None = None,
) -> Forecast
Forecast.from_padded(
    prefix_ref: PrefixRef,
    activities: np.ndarray,
    inter_event_minutes: np.ndarray,
    lengths: np.ndarray,
    truncated: np.ndarray | None = None,
) -> Forecast
```

`from_suffixes` gathers separately built samples. `from_padded` takes `[K, L]` padded activity
names and minutes and `[K]` lengths, and raises `ValueError` if the shapes disagree or a length
lies outside `[0, L]`. In both, `truncated` holds one flag per sample the model closed at the
length cap without ending it, and `None` means no sample was.

| Member | Type | Holds |
| --- | --- | --- |
| `prefix_ref` | `PrefixRef` | The prefix the samples continue. |
| `activities` | `np.ndarray` | `[E]` activity names of every event of every sample, sample after sample. |
| `inter_event_minutes` | `np.ndarray` | `[E]` float64 minutes before each event. |
| `offsets` | `np.ndarray` | `[K + 1]` int64: the event where each sample starts, then the past-the-end event. |
| `truncated` | `np.ndarray` | `[K]` bool: whether each sample was closed at the length cap. |
| `lengths` | `np.ndarray` | `[K]` int64: how many events each sample holds. |

`len(forecast)` is the number of samples, `forecast[k]` returns sample `k` as a `Suffix`, and
iterating a forecast yields its samples in order.

### `Suffix`

A frozen dataclass: one run of events after a prefix. `len(suffix)` is its number of events.

```python
Suffix(activities: Sequence[str] | np.ndarray, inter_event_minutes: Sequence[float] | np.ndarray)
```

`activities` holds the `[L]` activity names, and `inter_event_minutes` the `[L]` minutes before
each event, the first counted from the prefix's last event. It raises `ValueError` if the two
lengths differ or a time is negative or not finite.

## Evaluation

### `validate`

```python
validate(
    model: SuffixModel,
    task: Task,
    *,
    num_samples: int = 32,
    batch_size: int = 256,
    device: str | torch.device = 'cuda',
) -> Summary
```

Scores `model` on every scored validation prefix and returns each metric's mean. Raises
`ValueError` if `num_samples` is below 2, or the model returns a forecast for another prefix,
with another sample count, or with a sample longer than `task.max_suffix_length`. See
[Select on validation](../usage/select-on-validation.md).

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
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> Path
```

Scores the generations file against the observed test suffixes and writes the scores file to
`path`, which it returns. `workers` is the number of scoring processes, one per CPU up to 8 when
`None`. Raises `ValueError` if the generations come from another task, leaving any earlier file at
`path` as it was. See [Configure runs](../usage/configure-runs.md).

### `Summary`

A frozen dataclass: the equal-weight mean of every metric over a set of prefixes. See
[Scoring](../concepts/scoring.md#the-summary).

| Field | Type | Holds |
| --- | --- | --- |
| `prefixes` | `int` | How many prefixes were summarized. |
| `overall` | `pd.Series` | One mean per metric, indexed by metric name. |

## Results

### `GenerationsReader`

A generations file, open for reading one block of forecasts at a time. Use it as a context
manager. See [Save and load results](../usage/save-and-load-results.md#the-generations-file).

```python
GenerationsReader(path: str | Path)
```

Raises `ValueError` if the file is not a generations file or holds no pseval provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `provenance` | `Provenance` | Where the file comes from. |
| `num_prefixes` | `int` | How many prefixes the file answers. |
| `num_blocks` | `int` | How many blocks the file holds. |
| `read_block(index)` | `list[Forecast]` | The forecasts of block `index`, in file order. |
| `read()` | `list[Forecast]` | Every forecast of the file, in file order. |

### `Scores`

A frozen dataclass: the contents of a scores file. See
[Save and load results](../usage/save-and-load-results.md#the-scores-file).

```python
Scores.read(path: str | Path) -> Scores
```

Raises `ValueError` if the file is not a scores file or holds no pseval provenance.

| Member | Type | Holds |
| --- | --- | --- |
| `frame` | `pd.DataFrame` | One row per test prefix: `case_id`, `prefix_length`, `suffix_length`, then every metric in the order of `pseval.metrics.metric_names()`. |
| `provenance` | `Provenance` | Where the scores come from. |
| `summary()` | `Summary` | The equal-weight mean of every metric. |

### `Provenance`

A frozen dataclass: where a generations or scores file comes from. See
[Scoring](../concepts/scoring.md#comparable-results).

| Field | Type | Holds |
| --- | --- | --- |
| `model` | `str` | The model's name, as given to `generate`. |
| `task` | `str` | The digest of the task the file was produced on. |
| `generations` | `str \| None` | The digest of the generations file the scores were computed from, `None` for a generations file. |
