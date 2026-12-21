# Scoring

pseval scores a model one prefix at a time, and every number it reports is a mean over the
scored prefixes of one split. This page explains how a model's forecasts become those numbers and
when two of them can be compared. [Metrics](metrics/index.md) explains what each metric measures.

## One score per prefix

For each scored prefix, pseval compares the model's `K` samples with the observed suffix and
computes one value per metric. That prefix's **score**, a `pseval.Score`, holds its `PrefixRef`
and the value of every metric by name, as a forecast holds its `PrefixRef` and its samples. [Protocol](protocol.md#scored-prefixes) decides which prefixes are
scored. Every metric compares activities through the task's vocabulary: an activity that train
never holds, whether observed or sampled, counts as the one unknown activity `UNK` (see
[Models](models.md#activities-unseen-in-train)).

## Validation and test

pseval scores a split in one of two ways, and both compute the same metrics.

- **Validation.** `pseval.validate` asks the model for 32 samples per validation prefix by
  default, on every prefix or a
  [fixed random subset](../usage/configure-runs.md#validation-prefixes) of them, scores them in
  memory, and returns the summary. It writes no file, so you can call it on every candidate model
  while you select one. Which metric selects the model is your choice.
- **Test.** `pseval.generate` asks the model for 100 samples per test prefix by default and writes
  them to a generations file. `pseval.score` then scores that file against the observed test
  suffixes and writes a scores file with one score per test prefix, a row holding its `case_id`,
  `prefix_length`, and one column per metric.

The test split is scored only through these two files, so a reported result can be scored again
from the same generations, and its samples inspected. The different default sample counts still
estimate the same proper scores (see
[Fair estimates from samples](metrics/index.md#fair-estimates-from-samples)).

## The summary

A summary holds, for each metric, its equal-weight mean over the scored prefixes. A case
contributes one score per scored prefix, so a long case weighs more than a short one.
`pseval.validate` returns a summary directly, and `pseval.Summary.of` computes one from the
scores a scores file holds. Any other breakdown, such as by prefix length, starts from the rows
of the scores file (see [Save and load results](../usage/save-and-load-results.md)).

## Comparable results

Two results are comparable only when they come from the same task, and a result from one sample
per prefix only with another from one sample (see
[Point forecasts](metrics/index.md#point-forecasts)). A task's digest, a hash of
every file that decides a score (see [Tasks](tasks.md#what-a-task-holds)), identifies it, and
every file pseval writes records where it comes from in its **provenance**:

| File | Provenance |
| --- | --- |
| Generations file | The model's name and the task's digest. |
| Scores file | The model's name, the task's digest, and the digest of the generations file it was scored from. |

`pseval.score` refuses a generations file whose task digest differs from the task it is given.
Before comparing two scores files, check that their `provenance.task` digests are equal.
