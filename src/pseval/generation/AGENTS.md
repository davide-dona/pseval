# Generation Guide

Generation draws a model's suffixes for every test prefix and writes them to a generations file,
the only artifact a model contributes to its scores.

## Layout

| Module | Owns |
| --- | --- |
| `generate.py` | `generate`: test prefixes, batching, batch seeds, and the write loop. |
| `store.py` | The generations Parquet schema, `GenerationsWriter`, `GenerationsReader`, and `Generations`. |

## Contracts

- A model sees only `Log.prefixes` output, through `pseval.model.forecast`. Generation never reads an
  observed suffix: only `Scorer.score` joins draws with them.
- Test prefixes are sorted by prefix length and batched; batch `b` gets `batch_seed(seed, b)`.
- Forecasts are checked before they are written: names must be in the vocabulary, and
  `Scorer.require_forecast` checks the count, at least two, the length cap, and finite nonnegative
  minutes.
  Observed activities unseen in train are named `UNK`; a drawn one is an error.
- The file holds one row per prefix: its case id and length and, per draw, its activity names, dictionary
  encoded, float32 minutes, and truncation flag. Its `Record`, in the schema metadata, names
  the dataset, the model label, and the benchmark digest. The draw count is not stored: it is
  read from the draws. Prefixes and observed suffixes are not stored; scoring reads them from
  the benchmark.
- `GenerationsWriter` writes one row group per batch, and scoring parallelizes over row groups. A
  failure inside the writer removes the file.
