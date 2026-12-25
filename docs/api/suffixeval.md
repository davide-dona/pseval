# `suffixeval`

The main entry point. It holds what both settings share: tasks, their logs, and results. Every path
argument takes a `str` or a `pathlib.Path`.

- Tasks: [`Task`](#task), [`Recipe`](#recipe), [`Source`](#source), [`Protocol`](#protocol),
  [`Vocabulary`](#vocabulary), [`Statistics`](#statistics)
- Logs: [`Log`](#log), [`Case`](#case), [`Prefix`](#prefix), [`PrefixRef`](#prefixref),
  [`Suffix`](#suffix)
- Predictions: [`PredictedSuffix`](#predictedsuffix)
- Results: [`Score`](#score), [`Summary`](#summary), [`Provenance`](#provenance)

The model interface and the functions that evaluate a model live in
[`suffixeval.point`](point.md) and [`suffixeval.probabilistic`](probabilistic.md).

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
| `validation_conformance` | `float` | The share of scored validation prefixes whose case fully conforms to the Declare model mined on train. See [Conformance](../concepts/metrics/probabilistic/conformance.md#the-observed-reference). |
| `test_conformance` | `float` | The same share over the scored test prefixes. |
| `statistics` | `Statistics` | The statistics of the log. Raises `FileNotFoundError` on a task built before tasks held them. |
| `digest` | `str` | A hash of every file of the task except its statistics. Results are comparable only on equal digests. |

The test split has no property: a model sees test prefixes only through `generate`.
`test_conformance` is one number over the whole split, never a case.

### `Recipe`

A frozen dataclass: everything a task is built from. See [Build a custom
task](../usage/build-a-custom-task.md#write-a-recipe).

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

[Protocol](../concepts/protocol.md) explains each field and gives the values of the suffixeval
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
it. A model receives prefixes in its `predict` or `sample` method.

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
predicted suffix whose two lengths differ or whose times are negative or not finite.

## Predictions

### `PredictedSuffix`

Another name for `Suffix`: a suffix predicted by a model rather than read from the log.

## Results

### `Score`

A frozen dataclass: every metric of a model's prediction or forecast for one prefix. See
[Scoring](../concepts/scoring.md#one-score-per-prefix).

| Field | Type | Holds |
| --- | --- | --- |
| `prefix_ref` | `PrefixRef` | The prefix the scored answer continues. |
| `values` | `dict[str, float]` | The value of each metric, by its `group/metric` name (see [Metrics](../concepts/metrics/index.md#every-metric)). |

### `Summary`

A frozen dataclass: the equal-weight mean of every metric over a set of prefixes. See
[Scoring](../concepts/scoring.md#the-summary).

```python
Summary.of(scores: Iterable[Score]) -> Summary
```

`of` averages the scores of at least one prefix, each weighing the same. Raises `ValueError` if
there is none, or if they hold different metrics, as scores of the two settings do.

| Field | Type | Holds |
| --- | --- | --- |
| `prefixes` | `int` | How many prefixes were summarized. |
| `overall` | `dict[str, float]` | The mean of each metric, by its `group/metric` name. |

### `Provenance`

A frozen dataclass: where a generations or scores file comes from. See
[Scoring](../concepts/scoring.md#comparable-results).

| Field | Type | Holds |
| --- | --- | --- |
| `model` | `str` | The model's name, as given to `generate`. |
| `task` | `str` | The digest of the task the file was produced on. |
| `generations` | `str \| None` | The digest of the generations file the scores were computed from, `None` for a generations file. |
