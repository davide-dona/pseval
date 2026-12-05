# Model Guide

The model boundary: what a model is handed, what it must return, and the checks its answers must pass.

## Layout

| Module | Owns |
| --- | --- |
| `forecast.py` | `Suffix`, the events following a prefix, and `Forecast`, a model's samples for one prefix in flat arrays. |
| `protocol.py` | `SuffixModel`, the interface a model must implement. |
| `sampling.py` | `forecast_batches`: samples forecasts for every scored prefix of a log in batches and checks each. |

## Contracts

- A model sees only a `PrefixBatch`: never anything past a prefix's last event.
- A model owns its randomness: `sample` takes no seed, so a model seeds its own generator when it is built, as for training.
- A `Forecast` stores its `K` samples one after another in flat arrays: `activities` and float64 `inter_event_minutes` with one entry per event, and `[K + 1]` `offsets`, so that sample `k` is events `offsets[k]:offsets[k + 1]`. Downstream code works on these arrays directly. 
- A model builds a forecast with `Forecast.from_suffixes` from separate samples, or `Forecast.from_padded` from `[K, L]` padded arrays, and `forecast[k]` returns sample `k` as a `Suffix` view.
- A `Suffix` or `Forecast` checks its own data when built: it rejects negative or non-finite inter-event times. `forecast_batches` checks each forecast against its request: the prefix it answers, its sample count, and the length cap.