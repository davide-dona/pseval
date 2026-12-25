# Point Guide

Point suffix prediction: a model predicts one suffix per prefix.

## Layout

| Module | Owns |
| --- | --- |
| `_model.py` | `SuffixModel`, the interface a model implements: `predict`. |
| `_prediction.py` | `Prediction`, the setting's `Answer`. |
| `_generate.py`, `_score.py`, `_validate.py` | The public functions, each handing this setting's model, files and metrics to the shared pipeline. |
| `_generations.py`, `_scores.py` | The generations Parquet schema with its writer and reader, and the scores reader. |
| `_metrics/` | `NAMES` and `Metrics`, and one module per group, `activity`, `suffix_length`, `remaining_time`, `conformance`. See [`_metrics/AGENTS.md`](../_metrics/AGENTS.md). |

## Contracts

- The metrics are the standard ones of the suffix prediction literature. They need no GPU and no process pool.
- A model's answer is a prediction, never a forecast: a forecast is a distribution.
- `point` and `probabilistic` never import each other. What both need moves to a shared package.
