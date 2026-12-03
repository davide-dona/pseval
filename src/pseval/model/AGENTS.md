# Model Guide

The model boundary: what a model is handed, what it must return, and the checks its answers must pass.

## Layout

| Module | Owns |
| --- | --- |
| `forecast.py` | `Suffix`, the events following a prefix, and `Forecast`, a model's samples for one prefix in flat arrays. |
| `protocol.py` | `SuffixModel`, the interface a model must implement. |
| `sampling.py` | `forecast_batches`: helper functions for batching forecasts and checking their validity. |

## Contracts

- A model sees only a `log.PrefixBatch`: never anything past a prefix's last event.
- A model owns its randomness: `sample` takes no seed, so a model seeds its own generator when it is
  built, as for training. pseval sorts and batches prefixes but never seeds them.
- A `Forecast` stores its `K` samples one after another in flat arrays: `activities` and float64 `inter_event_minutes` with one entry per event, and `[K + 1]` `offsets`, so that sample `k` is events `offsets[k]:offsets[k + 1]`, the layout `pseval.ragged` documents. Downstream code works on these arrays directly, never on one Python object per sample. A model builds a forecast with `Forecast.from_suffixes` from separate samples, or `Forecast.from_padded` from `[K, L]` padded arrays, and `forecast[k]` returns sample `k` as a `Suffix` view.
- `Suffix` is one run of events, whether the suffix a case actually followed or one sample, and scoring treats them alike. Whether a sample was cut at the length cap is a property of sampling, so it lives on `Forecast.truncated`, not on `Suffix`.
- `Forecast.__post_init__` checks only the layout: offsets rising from 0 to the event count, one time per activity, and one truncation flag per sample. Content is checked in `forecast_batches`.
- `forecast_batches` is the only place forecast content is checked: that each answers its prefix in order, the sample count, at least two, the length cap, and finite nonnegative minutes. Everything downstream trusts them.
- `forecast.py` depends only on `pseval.log` and `pseval.ragged`; neither imports this package.
