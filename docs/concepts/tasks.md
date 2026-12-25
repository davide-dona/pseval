# Tasks

A task is one directory holding everything an evaluation needs: the splits a model learns from
and is tested on, the state fitted on train that bounds generation and scoring, and the recipe it
was built from. The suffixeval benchmark is the collection of ten published tasks, and you can build
your own task in the same format (see [Build a custom task](../usage/build-a-custom-task.md)).

## Published tasks

Each published task is built from one public event log:

| Task | Event log |
| --- | --- |
| `sepsis` | [Sepsis Cases](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460): patient pathways in a Dutch hospital. |
| `bpic12` | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f): loan applications at a Dutch bank. |
| `bpic17` | [BPI Challenge 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b): loan applications at a Dutch bank. |
| `bpic19` | [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1): purchase orders at a multinational company. |
| `sp2020` | [SP2020](https://doi.org/10.5281/zenodo.3928487): device repairs at a home appliances vendor. |
| `bpic20_domestic` | [BPI Challenge 2020, Domestic Declarations](https://doi.org/10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5): expense claims for domestic trips at a university. |
| `bpic20_permit` | [BPI Challenge 2020, Travel Permit Data](https://doi.org/10.4121/uuid:ea03d361-a7cd-4f5e-83d8-5fbdf0362550): travel permits at a university, with the claims that follow them. |
| `hospital_billing` | [Hospital Billing](https://doi.org/10.4121/uuid:76c46b83-c930-4798-a1c9-4be94dfeb741): billing of medical services at a regional hospital. |
| `traffic_fines` | [Road Traffic Fine Management Process](https://doi.org/10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5): road traffic fines, from creation to payment or credit collection. |
| `helpdesk` | [Helpdesk](https://doi.org/10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb): tickets at the help desk of an Italian software company. |

An activity is the event's name in the log, except in `bpic12`, where it joins the name and the
lifecycle transition, such as `A_SUBMITTED-COMPLETE`, as the log's own activity classifier does.

Some logs record on a case's early events what is only known later, such as `isClosed` in
`hospital_billing`. The tasks from `sp2020` on leave such attributes out. The [dataset
card](https://huggingface.co/datasets/446f6e6e79/suffixeval) lists every change made to a log, and
the license each task keeps from its log. Several licenses allow non-commercial use only.

Open a task of the benchmark by name:

```python
task = suffixeval.Task.from_hub('bpic17')
```

The tasks live in a Hugging Face dataset repository, one folder per task. `from_hub` downloads
the task's latest version into the Hugging Face cache, and reads the cached copy when it is
current.

## Local tasks

Open any task directory on disk, such as one built with `suffixeval.Task.build` (see
[Build a custom task](../usage/build-a-custom-task.md)):

```python
task = suffixeval.Task.from_directory('tasks/mylog')
```

## What a task holds

| File | Holds |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | The three splits, one row per case. |
| `recipe.json` | The recipe the task was built from: name, original log, protocol. |
| `metadata.json` | Fitted on train: the vocabulary, the signature kernel's time scale, and `max_suffix_length` (see [Protocol](protocol.md#what-is-fitted-on-train)). Measured on the evaluation splits: `validation_conformance` and `test_conformance`, the observed reference of the conformance metric (see [Conformance](metrics/probabilistic/conformance.md#the-observed-reference)). |
| `declare.json` | The Declare model, mined on train (see [Conformance](metrics/probabilistic/conformance.md)). |
| `statistics.json` | The [statistics](#statistics) of the log. |
| `LICENSE.md` | The citation and license of the original log, and the changes made to it. Only in the published tasks from `sp2020` on: a task you build needs none. |

Every split stores one row per case, in the order of case start, with the same columns:

| Column | Holds |
| --- | --- |
| `case_id` | The case's id. |
| `shortest_prefix_length` | The length of the case's shortest scored prefix (see [Protocol](protocol.md#scored-prefixes)). |
| `longest_prefix_length` | The length of the case's longest scored prefix. |
| `timestamps`, `activities`, `resources` | The case's events in time order, one list each, the timestamps in naive UTC at nanosecond resolution. A missing resource is null. |
| `attributes` | The recipe's case columns, a struct under their original names. Absent when the recipe names none. |
| `event_attributes` | Every other column of the original log, a struct holding one list per column under its original name. Absent when the log holds none. |

`suffixeval.Log` reads a split as its cases, each a `suffixeval.Case` holding its events: see
[Models](models.md#what-a-model-reads).

`task.digest` is a hash of every file of the task except `statistics.json` and `LICENSE.md`, which
never affect a score. Two tasks with the same digest hold the same splits, recipe, and fitted
state, which is what makes two results comparable (see [Scoring](scoring.md#comparable-results)).

## Statistics

`task.statistics` describes the log of a task, for example to fill the table of logs of a paper.
Every number covers the three splits together, after filtering, unless stated otherwise:

| Field | Holds |
| --- | --- |
| `num_original_cases` | The cases of the original log, before filtering. |
| `num_cases`, `num_events` | The cases and their events. |
| `num_variants` | The distinct activity sequences of the cases. |
| `num_activities` | The distinct activities. |
| `mean_case_length`, `std_case_length` | The mean and standard deviation of the events per case. |
| `num_test_prefixes` | The [scored prefixes](protocol.md#scored-prefixes) of the test split. |
| `shared_prefix_rate` | The share of prefixes that are shared. |
| `suffix_divergence` | The probability that another case sharing the prefix continues with different activities, averaged over the shared prefixes. |
| `suffix_distance` | The mean normalized Damerau-Levenshtein distance between the activities two cases sharing the prefix continue with, averaged over the shared prefixes. |

The last three say how uncertain the future of a case is. A prefix is **shared** when another
case starts with the same activities and continues past them. Every prefix of every case counts
once, except the whole case, so a frequent prefix weighs more. At a `suffix_divergence` of 0 the
activities so far determine the rest, and at 1 no two cases sharing a prefix continue alike. Read
both suffix numbers beside `shared_prefix_rate`, since they say nothing about the other prefixes;
they are `None` when no prefix is shared.

Prefixes are compared on activities alone. Times, resources, and other attributes may explain
part of the variation, so it is the uncertainty given the activities, not that of the process.
