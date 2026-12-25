# Generation Guide

Generation asks a model about every test prefix and writes its answers to a generations file. `generate.py` owns the test prefixes and the write loop, `write_generations`, for any setting. Each setting owns its generations file, `GenerationsWriter` and `GenerationsReader`, in its `_generations.py`.

## Contracts

- Generation never reads an observed suffix.
- Answers are checked once, inside `answer_batches`, right after the model gives them and before they are written. Nothing downstream checks them again, scoring trusts them.
- A generations file holds one row per test prefix: the `_artifact.PREFIX_FIELDS` columns (`case_id`, `prefix_length`), then the setting's own columns. Its `Provenance`, in the schema metadata, names the model and the task digest.
