# Tasks

A task is one directory holding everything an evaluation needs: the splits a model learns from
and is tested on, the state fitted on train that bounds generation and scoring, and the recipe it
was built from. The pseval benchmark is the collection of four published tasks, and you can build
your own task in the same format (see [Build a custom task](../usage/build-a-custom-task.md)).

## Published tasks

Each published task is built from one public event log:

| Task | Event log |
| --- | --- |
| `sepsis` | Sepsis Cases: patient pathways in a Dutch hospital. |
| `bpic12` | BPI Challenge 2012: loan applications at a Dutch bank. |
| `bpic17` | BPI Challenge 2017: loan applications at a Dutch bank. |
| `bpic19` | BPI Challenge 2019: purchase orders at a multinational company. |

Open a task of the benchmark by name:

```python
task = pseval.Task.from_hub('bpic17')
```

The tasks live in a Hugging Face dataset repository, one folder per task. `from_hub` downloads
the task's latest version into the Hugging Face cache, and reads the cached copy when it is
current.

## Local tasks

Open any task directory on disk, such as one built with `pseval.Task.build` (see
[Build a custom task](../usage/build-a-custom-task.md)):

```python
task = pseval.Task.from_directory('tasks/mylog')
```

## What a task holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per case. |
| `recipe.json` | The recipe the task was built from: name, original log, protocol. |
| `metadata.json` | Fitted on train: the vocabulary, the signature kernel's time scale, and `max_suffix_length` (see [Protocol](protocol.md#what-is-fitted-on-train)). Measured on the evaluation splits: `validation_conformance` and `test_conformance`, the observed reference of the conformance metric (see [Conformance](metrics/conformance.md#the-observed-reference)). |
| `declare.json` | The Declare model, mined on train (see [Conformance](metrics/conformance.md)). |

Every split stores one row per case, in the order of case start, with the same columns:

| Column | Holds |
| --- | --- |
| `case_id` | The case's id. |
| `shortest_prefix_length` | The length of the case's shortest scored prefix (see [Protocol](protocol.md#scored-prefixes)). |
| `longest_prefix_length` | The length of the case's longest scored prefix. |
| `timestamps`, `activities`, `resources` | The case's events in time order, one list each, the timestamps in naive UTC at nanosecond resolution. A missing resource is null. |
| `attributes` | The recipe's case columns, a struct under their original names. Absent when the recipe names none. |
| `event_attributes` | Every other column of the original log, a struct holding one list per column under its original name. Absent when the log holds none. |

`pseval.Log` reads a split as its cases, each a `pseval.Case` holding its events: see
[Models](models.md#what-a-model-reads).

`task.digest` is a hash of every file of the task. Two tasks with the same digest hold the same
splits, recipe, and fitted state, which is what makes two results comparable (see
[Scoring](scoring.md#comparable-results)).
