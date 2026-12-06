# Tasks

The pseval benchmark is a collection of four tasks: `sepsis`, `bpic12`, `bpic17`, and `bpic19`.
Each task comes from one event log. A task is one directory holding everything an evaluation
needs: the splits a model learns from and is tested on, the state fitted on train that bounds
generation and scoring, and the recipe it was built from. You can build your own task in the same
format (see [Custom tasks](custom-tasks.md)).

## Published tasks

Open a task of the benchmark by name:

```python
task = pseval.Task.from_hub('bpic17')
```

The tasks live in a Hugging Face dataset repository, one folder per task. `from_hub` downloads
the task's latest version into the Hugging Face cache, and reads the cached copy when it is
current. Every generations and scores file records the digest of the task it was produced on, so
two results are comparable only when their digests match.

## Local tasks

Open any task directory on disk, such as one built with `pseval.Task.build`:

```python
task = pseval.Task.from_directory('tasks/mylog')
```

## What a task holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per case. |
| `recipe.json` | The recipe the task was built from: name, original log, protocol. |
| `metadata.json` | Fitted on train: the vocabulary, the signature kernel's time scale, and `max_suffix_length`, the most events a sample may hold. |
| `declare.json` | The Declare model, mined on train. |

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

`task.max_suffix_length` is the longest train case minus one, since a prefix holds at least
one event.

`task.digest` is a hash of every file. Every generations and scores file records the digest
of the task it came from, and pseval refuses to score or compare files from another task.
