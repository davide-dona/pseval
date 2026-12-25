# Scoring Guide

Scoring computes the `Score` of each answer, stores scores, and summarizes them, for any setting. It never asks a model.

## Layout

| Module | Owns |
| --- | --- |
| `scorer.py` | The public `Score`, and `Scorer`: a `MetricSet` and one split's traces, which joins a batch of answers with their observed suffixes and returns their `Score`s. |
| `score.py` | `write_scores`: an open generations file scored and written as a scores file, with progress. |
| `store.py` | The scores Parquet schema for given metric names, `ScoresWriter`, and `MetricScoresReader`, which each setting's public `ScoresReader` fixes to its own metrics. |
| `summary.py` | `Summary` and `Summary.of`: the equal-weight mean of every metric over a set of `Score`s, which must all hold the same metrics. |

## Contracts

- Scoring composes and the metrics compute: `Scorer` builds each `ScoredPrefix` from an answer and its case's trace, and reaches the metrics only through `MetricSet`.
- Answers are trusted: they were checked by `answer_batches` when the model gave them, so scoring checks them again nowhere.
- `Scorer` scores in its caller's process and knows nothing of workers. It keeps only each case's activities and inter-event minutes, so a copy sent to another process is light.
- The scores file mirrors the generations file: one row per prefix, the `_artifact.PREFIX_FIELDS` columns then one float64 column per metric, in the order of the setting's `NAMES`, each batch written as soon as it is scored. The columns tell the settings apart, so a reader refuses the other setting's file. Its `Provenance` names the model, the task, and the generations file.
- A score holds no observed data, such as the observed suffix length: a breakdown by it reads the task.
