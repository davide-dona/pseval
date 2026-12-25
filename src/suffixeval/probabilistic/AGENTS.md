# Probabilistic Guide

Probabilistic suffix prediction: a model samples `K` suffixes per prefix.

## Layout

| Module | Owns |
| --- | --- |
| `_model.py` | `SuffixModel`, the interface a model implements: `sample`. |
| `_forecast.py` | `Forecast`, the setting's `Answer`: a model's samples for one prefix. |
| `_sampling.py` | `sampler`: a model asked for a fixed number of samples per prefix, that number checked. |
| `_generate.py`, `_score.py`, `_validate.py` | The public functions, each handing this setting's model, files and metrics to the shared pipeline. |
| `_generations.py`, `_scores.py` | The generations Parquet schema with its writer and reader, and the scores reader. |
| `_workers.py` | `Workers`: the spawned processes that score the batches of forecasts they are sent, a bounded number in flight, each with its own CUDA memory share, and the default worker count. |
| `_metrics/metrics.py`, `_metrics/groups/` | `NAMES` and `Metrics`, and one module per group, `joint`, `activity`, `suffix_length`, `remaining_time`, `conformance`, and `legacy`. See [`_metrics/AGENTS.md`](../_metrics/AGENTS.md). |
| `_metrics/kernels/matrix.py` | `KernelMatrix`, the normalized kernel values of one prefix's samples among themselves and with the observed suffix, and `distinct_suffixes`: the `DistinctSuffixes` of a batch, each with the `SuffixIndices` of every prefix. |
| `_metrics/kernels/suffix.py` | Every kernel a group uses: the joint and activity signature kernels, and the exact, bigram, and normalized Damerau-Levenshtein kernels `1 - d`, each the kernel matrices of a batch. |
| `_metrics/kernels/distance.py` | The exact and bigram distances between activity code sequences, and the kernel matrices `1 - d` of a batch for a given distance. |
| `_metrics/kernels/signature/` | The signature kernel: `embedding.py` the paths, `kernel.py` the normalized kernel matrices of a batch for given paths, each distinct pair of paths solved once, `solver.py` the pySigLib call. |
| `_metrics/scoring_rules/kernel.py` | The fair kernel score of a `KernelMatrix` and its spread term. |
| `_metrics/scoring_rules/scalar.py` | The fair CRPS of scalar samples, its spread term, and the randomized PIT with its seeded noise. |

## Contracts

- `point` and `probabilistic` never import each other. What both need moves to a shared package.
- A model owns its randomness: `sample` takes no seed, so a model seeds its own generator when it is built, as for training.
- A `Forecast` holds its `K` samples as a tuple of `PredictedSuffix`. Downstream code reads the samples directly. A model builds it from separate samples with the constructor, or from `[K, L]` padded arrays with `Forecast.from_padded`, and names its prefix with `PrefixRef.of`.
- The generations file nests a list of structs, one per sample, each holding its `activities` and `inter_event_minutes`.
- Scoring reads the generations file in batches of `score_batch_size`, which bounds the memory of one kernel solve and owes nothing to the batch size the forecasts were sampled with.
- `Metrics` is copied to each scoring process, so it holds plain values only.
- Samples and the observed suffix stay separate values from `ScoredPrefix` to every metric, and the kernel matrix as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position, except where an external call takes one flat batch: `kernels/signature/solver.py` gathers the paths into one table of points for pySigLib.
- Every kernel builds its kernel matrices from `matrix.distinct_suffixes`, so each distinct suffix of a batch is coded or embedded once.
- Groups take their kernel matrices from `kernels/suffix.py` only. `kernels/distance.py` and `kernels/signature/` compute a family of kernels and never name a group or a kernel a group uses.
- Only the suffix kernels read the vocabulary: they code each activity, the signature kernels as a path axis, and every activity unseen in train as `UNK`.
- `docs/concepts/metrics/` documents whether each metric is proper and whether it ranks. Neither exists in code.
