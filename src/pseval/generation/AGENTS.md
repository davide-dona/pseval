# Generation Guide

Generation samples a model's suffixes for every test prefix and writes them to a generations file,
the only artifact a model contributes to its scores.

## Layout

| Module | Owns |
| --- | --- |
| `generate.py` | `generate`: the test prefixes and the write loop. |
| `store.py` | The generations Parquet schema and its encoding, `GenerationsWriter` and `GenerationsReader`, on the `pseval.artifact` base. |

## Contracts

- A model sees only the prefixes of `benchmark.read_test_set`, through
  `pseval.model.sampling.forecast_batches`, which sorts prefixes by length and batches
  them, exactly as `validate` does. The model owns its randomness: pseval passes no seed. Generation never reads
  an observed suffix: only `Scorer.score` joins samples with them.
- Forecasts are checked once, inside `forecast_batches`, right after sampling and before they are
  written: that each forecast answers its prefix in order, the sample count, at least two,
  `benchmark.max_suffix_length`, and finite nonnegative minutes. Activity names are not checked:
  the scorer maps any name unseen in train to `UNK`. Nothing downstream checks them again: only
  `generate` writes generations files, and scoring trusts them.
- The file holds one row per prefix, a `Forecast`: the `artifact.PREFIX_FIELDS` columns
  (`case_id`, `prefix_length`) and, per sample, its activity names, dictionary encoded, float64
  `inter_event_minutes`, and its `Forecast.truncated` flag. Times are stored at the precision a
  model returns them, so a file scores exactly as the forecasts it was written from, as `validate`
  scores them in memory. The writer builds Arrow arrays from the forecasts' flat arrays, and the
  reader hands back forecasts whose arrays are views of one block's columns. Its `Provenance`, in the schema metadata, names the
  dataset, the model name, and the benchmark digest. The sample count is not stored: it is read from
  the samples. Observed suffixes are not stored; scoring reads them from the benchmark.
- `GenerationsWriter` writes one block, a Parquet row group, per batch, and scoring parallelizes
  over blocks, `GenerationsReader.num_blocks` of them. A failure inside the writer removes the
  file. `GenerationsReader` checks the file's columns against the module's `SCHEMA` and raises
  `ValueError` on any other file.
