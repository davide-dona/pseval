# Tasks

A task is one directory holding everything an evaluation needs: the splits a model learns from
and is tested on, the state fitted on train that bounds generation and scoring, and the recipe it
was built from. The pseval benchmark is the collection of four published tasks, and you can build
your own task in the same format (see [Build a custom task](../usage/build-a-custom-task.md)).

## Published tasks

Each published task is built from one public event log:

| Task | Event log |
| --- | --- |
| `sepsis` | [Sepsis Cases](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460): patient pathways in a Dutch hospital. |
| `bpic12` | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f): loan applications at a Dutch bank. |
| `bpic17` | [BPI Challenge 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b): loan applications at a Dutch bank. |
| `bpic19` | [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1): purchase orders at a multinational company. |

An activity is the event's name in the log, except in `bpic12`, where it joins the name and the
lifecycle transition, such as `A_SUBMITTED-COMPLETE`, as the log's own activity classifier does.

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
