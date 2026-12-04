# Benchmarks

A benchmark is one directory holding everything an evaluation needs: the splits a model learns
from and is tested on, the length cap of its samples, the scorer, and the recipe it was built
from. pseval publishes four benchmarks, each with the scores of its reference model, and you can
build your own with the same format (see [Custom benchmarks](custom-benchmarks.md)).

## Published benchmarks

Open a published benchmark by name, one of `sepsis`, `bpic12`, `bpic17`, and `bpic19`, the
members of `pseval.Published`:

```python
benchmark = pseval.Benchmark.from_hub('bpic17')
benchmark = pseval.Benchmark.from_hub(pseval.Published.BPIC17)
```

Read a published benchmark's reference scores, which `pseval.skill` compares a model's scores
with, by the same name:

```python
reference = pseval.published_reference('bpic17')
```

The benchmarks and their reference scores live in a Hugging Face dataset repository. Each pseval
release pins one commit of it and the digests of every benchmark and reference scores file there:
`from_hub` and `published_reference` download that commit into the Hugging Face cache and refuse
a download whose files differ. So a pseval version always scores on the benchmarks it was
released with. A cached download is not downloaded again.

## Local benchmarks

Open any benchmark directory on disk, such as one built with `pseval.preprocessing.build`:

```python
benchmark = pseval.Benchmark.from_directory('benchmarks/mylog')
```

## What a benchmark holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per case. |
| `recipe.json` | The recipe the benchmark was built from: name, original log, protocol. |
| `scorer.json`, `declare_hard.json`, `declare_soft.json` | The scorer fitted on train. |
| `benchmark.json` | `max_suffix_length`, the most events a sample may hold. |

Every split stores one row per case, in the order of case start, with the same columns:

| Column | Holds |
| --- | --- |
| `case_id` | The case's id. |
| `shortest_prefix_length` | The length of the case's shortest scored prefix (see [Protocol](protocol.md#scored-prefixes)). |
| `case_start` | The timestamp of the case's first event. |
| The recipe's case columns | The case attributes, under their original names. |
| `events` | The case's events in time order, a list of structs holding `activity`, `resource`, `inter_event_minutes`, and the other columns of the original log. |

Events hold no timestamp: an event's time is its case's `case_start` plus the inter-event minutes
up to and including it.

`pseval.Log` reads a split as a table of cases and a table of events: see
[Models](models.md#what-a-model-reads).

`benchmark.max_suffix_length` is the longest case over the three splits minus one, since a
prefix holds at least one event.

`benchmark.digest` is a hash of every file. Every generations and scores file records the digest
of the benchmark it came from, the reference scores included, and pseval refuses to score or
compare files from another benchmark.
