# Generation Guide

Generation samples a model's suffixes for every test prefix and writes them to a generations file.

## Layout

| Module | Owns |
| --- | --- |
| `generate.py` | `generate`: the test prefixes and the write loop. |
| `store.py` | The generations Parquet schema and its encoding, `GenerationsWriter` and `GenerationsReader` |

## Contracts

- The model owns its randomness: pseval passes no seed. 
- Generation never reads an observed suffix.
- Forecasts are checked once, inside `forecast_batches`, right after sampling and before they are written. Nothing downstream checks them again, scoring trusts them.
- The file holds one row per test prefix: 
    1. the `_artifact.PREFIX_FIELDS` columns, (`case_id`, `prefix_length`);
    2. a nested list of structs, one per sample, each holding its `activities`,
    `inter_event_minutes`, and its `Forecast.truncated` flag.

    Its `Provenance`, in the schema metadata, names the model and the task digest.
- `GenerationsWriter` writes one block per batch, and `GenerationsReader` reads one batch per block; both take the block handling from `_artifact.py` and own only the schema and how one forecast maps to one row.
