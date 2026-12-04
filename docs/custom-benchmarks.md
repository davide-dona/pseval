# Custom benchmarks

You can build a benchmark from any event log stored as a CSV file, with the same protocol as the
published ones. A build reads a **recipe**: the benchmark's name, a `Source` that says how to read
the log, and a `Protocol` that says how to filter and split it. The resulting directory works
with every pseval function exactly like a published benchmark.

## Write a recipe

```python
import pseval

recipe = pseval.Recipe(
    name='mylog',
    source=pseval.Source(
        separator=',',
        case_column='Case ID',
        activity_column='Activity',
        resource_column='Resource',
        timestamp_column='Complete Timestamp',
    ),
    protocol=pseval.Protocol(),
)
```

`Source` describes the original CSV file:

| Field | Meaning |
| --- | --- |
| `separator` | The CSV field separator. |
| `case_column`, `activity_column`, `resource_column`, `timestamp_column` | The original columns renamed to `case_id`, `activity`, `resource`, and `timestamp`. The timestamps become each case's `case_start` and each event's `inter_event_minutes`. |
| `text_columns` | Further columns read as text instead of inferred, such as codes with leading zeros. Empty by default. |
| `case_columns` | Further columns holding case attributes rather than event attributes, such as a customer segment. Each must hold one value per case. Empty by default, so every column is an event attribute. |

The original log may not already hold a column named `case_id`, `activity`, `resource`,
`timestamp`, `case_start`, or `inter_event_minutes` besides the four it renames. A case column may not be one
of those four, nor be named `shortest_prefix_length` or `events`, which the split format adds.

`Protocol()` is the pseval protocol, the one every published benchmark uses. Change a field
only if you mean to evaluate under a different protocol; [Protocol](protocol.md) explains what
each one controls.

## Build and open

```python
from pseval import preprocessing

benchmark = preprocessing.build(recipe, log_path='logs/mylog.csv', directory='benchmarks/mylog')
```

`build` filters and splits the log, fits the scorer on train, and writes the directory. It
refuses a directory that already exists. Later, open the benchmark with:

```python
benchmark = pseval.Benchmark.from_directory('benchmarks/mylog')
```

`pseval.skill` compares a model's scores with the scores of a reference model, which a published
benchmark ships with. For your own benchmark, score the reference once and keep its scores file
beside your other results:

```python
pseval.score_reference(benchmark, path='reference_scores.parquet')
```

Like `pseval.score`, it takes `workers` and `device` arguments.

The directory stores the recipe as `recipe.json`, so it records exactly how it was made. To
build again from that file, read it with `pseval.Recipe.load(path)`. Loading requires
every field: a recipe file never silently takes a default from a newer pseval release.

## Reproducibility

A build is deterministic. Building the same recipe from the same log with the same pseval
version gives a benchmark with the same `benchmark.digest`, so you can check a benchmark by
rebuilding it into another directory and comparing the two digests. The Parquet bytes depend on
the pandas and pyarrow versions, so build in pseval's locked environment.
