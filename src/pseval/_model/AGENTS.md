# Model Guide

The model boundary: what a model is handed, what it must return, and the checks its answers must pass.

## Layout

| Module | Owns |
| --- | --- |
| `forecast.py` | `PredictedSuffix`, a `Suffix` a model sampled, and `Forecast`, a model's samples for one prefix. |
| `protocol.py` | `SuffixModel`, the interface a model must implement. |
| `sampling.py` | `forecast_batches`: samples forecasts for every scored prefix of a log in batches and checks each. |

## Contracts

- A model sees only a list of `Prefix` objects, built by `Log.prefix`, which copies: never anything past a prefix's last event.
- A model owns its randomness: `sample` takes no seed, so a model seeds its own generator when it is built, as for training.
- A `Forecast` holds its `K` samples as a tuple of `PredictedSuffix`, and one truncation flag per sample. Downstream code reads the samples directly.
- A model builds a forecast from separate samples with the `Forecast` constructor, or from `[K, L]` padded arrays with `Forecast.from_padded`, and names its prefix with `PrefixRef.of`.
- `forecast_batches` is the one border a model's answers cross, and it checks them all: the prefix each forecast answers, its sample count, the length cap, and that each sample holds one finite, non-negative inter-event time per activity. `PredictedSuffix` is a log `Suffix` and checks nothing itself; `Forecast` checks only that it holds one truncation flag per sample.