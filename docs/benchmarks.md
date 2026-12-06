# Benchmarks

A benchmark is one directory holding everything an evaluation needs: the splits a model learns
from and is tested on, the limits of what a model may generate, the components scoring reads, and the recipe it was built
from. pseval publishes four benchmarks, and you can
build your own with the same format (see [Custom benchmarks](custom-benchmarks.md)).

## Published benchmarks

Open a published benchmark by name, one of `sepsis`, `bpic12`, `bpic17`, and `bpic19`:

```python
benchmark = pseval.Benchmark.from_hub('bpic17')
```

The benchmarks live in a Hugging Face dataset repository. `from_hub` downloads its latest
version into the Hugging Face cache, and
read the cached copy when it is current. Every generations and scores file records the digest of
the benchmark it was produced on, so two results are comparable only when their digests match.

## Local benchmarks

Open any benchmark directory on disk, such as one built with `pseval.Benchmark.build`:

```python
benchmark = pseval.Benchmark.from_directory('benchmarks/mylog')
```

## What a benchmark holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per case. |
| `recipe.json` | The recipe the benchmark was built from: name, original log, protocol. |
| `vocabulary.json` | The activity vocabulary, fitted on train. |
| `declare.json` | The Declare model, mined on train. |
| `time_scale.json` | The signature kernel's time scale, fitted on train. |
| `generation_limits.json` | `max_suffix_length`, the most events a sample may hold. |

Every split stores one row per case, in the order of case start, with the same columns:

| Column | Holds |
| --- | --- |
| `case_id` | The case's id. |
| `shortest_prefix_length` | The length of the case's shortest scored prefix (see [Protocol](protocol.md#scored-prefixes)). |
| `longest_prefix_length` | The length of the case's longest scored prefix. |
| `case_start` | The timestamp of the case's first event. |
| The recipe's case columns | The case attributes, under their original names. |
| `events` | The case's events in time order, a list of structs holding `activity`, `resource`, `inter_event_minutes`, and the other columns of the original log. |

Events hold no timestamp: an event's time is its case's `case_start` plus the inter-event minutes
up to and including it.

`pseval.Log` reads a split as a table of cases and a table of events: see
[Models](models.md#what-a-model-reads).

`benchmark.generation_limits.max_suffix_length` is the longest case over the three splits minus one, since a
prefix holds at least one event.

`benchmark.digest` is a hash of every file. Every generations and scores file records the digest
of the benchmark it came from, and pseval refuses to score or
compare files from another benchmark.
