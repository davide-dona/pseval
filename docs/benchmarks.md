# Benchmarks

A benchmark is one directory holding everything an evaluation needs: the splits a model learns
from and is tested on, the length cap of its samples, the scorer, and the recipe it was built
from. pseval publishes four benchmarks, and you can build your own with the same format (see
[Custom benchmarks](custom-benchmarks.md)).

## Published benchmarks

Open a published benchmark by name, one of `sepsis`, `bpic12`, `bpic17`, and `bpic19`, the
members of `pseval.Published`:

```python
benchmark = pseval.Benchmark.from_hub('bpic17')
benchmark = pseval.Benchmark.from_hub(pseval.Published.BPIC17)
```

The benchmarks live in a Hugging Face dataset repository. Each pseval release pins one commit of
it and the digest of every benchmark there: `from_hub` downloads that commit into the Hugging
Face cache and refuses a download whose files differ. So a pseval version always scores on the
benchmarks it was released with. A cached benchmark is not downloaded again.

## Local benchmarks

Open any benchmark directory on disk, such as one built with `pseval.preprocessing.build`:

```python
benchmark = pseval.Benchmark.from_directory('benchmarks/mylog')
```

## What a benchmark holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per event. |
| `recipe.json` | The recipe the benchmark was built from: name, original log, protocol. |
| `task.json` | `max_suffix_length`, the most events a sample may hold. |
| `scorer.json`, `declare_hard.json`, `declare_soft.json` | The scorer fitted on train. |
| `reference_scores.parquet` | The reference model's scores, which `pseval.skill` compares with. |

Every split stores the same columns: `case_id`, `activity`, `resource`, `timestamp`,
`inter_event_minutes`, the other columns of the original log, and `shortest_prefix_length`,
which marks the prefixes scored on each case (see [Protocol](protocol.md#scored-prefixes)).
`pseval.Log` takes that last column out of the events it shows a model.

`benchmark.digest` is a hash of every file except the reference scores. Every generations and
scores file records the digest of the benchmark it came from, and pseval refuses to score or
compare files from another benchmark.
