# Build a custom task

You can build a task from any event log stored as a CSV file, with the same protocol as the
published ones. A build reads a **recipe**: the task's name, a `Source` that says how to read
the log, and a `Protocol` that says how to filter and split it. The resulting directory works
with every suffixeval function exactly like a published task.

## Write a recipe

```python
import suffixeval

recipe = suffixeval.Recipe(
    name='mylog',
    source=suffixeval.Source(
        separator=',',
        case_column='Case ID',
        activity_column='Activity',
        resource_column='Resource',
        timestamp_column='Complete Timestamp',
        text_columns=(),
        case_columns=(),
    ),
    protocol=suffixeval.Protocol(
        validation_fraction=0.2,
        test_fraction=0.2,
        max_length_percentile=98.5,
        max_duration_percentile=95.0,
        declare_min_support=0.05,
        declare_min_confidence=1.0,
        declare_max_cardinality=2,
    ),
)
```

`Source` describes the original CSV file:

| Field | Meaning |
| --- | --- |
| `separator` | The CSV field separator. |
| `case_column`, `activity_column`, `resource_column`, `timestamp_column` | The original columns holding each event's case id, activity, resource, and time. The first three are read as text. The timestamps are converted to naive UTC and kept on each event; one without a UTC offset is taken as UTC, so a log in local time must give its offsets. |
| `text_columns` | Further columns read as text instead of inferred, such as codes with leading zeros. |
| `case_columns` | Further columns holding case attributes rather than event attributes, such as a customer segment. Each must hold one value per case. Every other column is an event attribute. |

Every event needs an activity and a timestamp; a resource may be missing. An event missing its
case id belongs to no case and is dropped. Only an empty field is missing: text such as `NA` or
`NaN` is read as a value, so leave a missing number empty. A case column may not be one of the
four structural columns. Every other column keeps its original name, whatever it is.

The `Protocol` above holds the values of the suffixeval protocol, the one every published task uses.
Any published recipe holds them too, as `suffixeval.Task.from_hub(name).recipe.protocol`. Change a
field only if you mean to evaluate under a different protocol, since results under different
protocols are not comparable. [Protocol](../concepts/protocol.md) explains what each field
controls.

## Build and open

```python
task = suffixeval.Task.build(recipe, log_path='logs/mylog.csv', directory='tasks/mylog')
```

`Task.build` filters and splits the log, fits the state of the train split (see
[Protocol](../concepts/protocol.md#what-is-fitted-on-train)), and writes the directory. It refuses
a directory that already exists. Later, open the task with:

```python
task = suffixeval.Task.from_directory('tasks/mylog')
```

The directory stores the recipe as `recipe.json`, so it records exactly how it was made (see
[Tasks](../concepts/tasks.md#what-a-task-holds)). `recipe.save(path)` writes a recipe to any file,
and `suffixeval.Recipe.load(path)` reads it back to build again. Loading requires every field: a
recipe has no defaults, so a recipe file keeps its meaning across suffixeval releases.

## Reproducibility

A build is deterministic. Building the same recipe from the same log with the same suffixeval
version gives a task with the same `task.digest`, so you can check a task by
rebuilding it into another directory and comparing the two digests. The Parquet bytes depend on
the pandas and pyarrow versions, so build in suffixeval's locked environment.
