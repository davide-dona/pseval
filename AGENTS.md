# pseval

pseval is the evaluation protocol for probabilistic suffix prediction: a model samples suffixes for
observed process prefixes, and pseval scores them, owning everything that decides what a reported
number means, from splits to metrics. Training and selection belong to the model author.

The repository is still under development, so any signature or public API can freely change.
No need to add retrocompatibility, benchmarks will be regenerated from scratch once the protocol is stable.

## Safety and Correctness

- Do not add tests unless Davide asks for them.
- Never expose a model to anything past a prefix's last event, and fit protocol state on the train
  split only.
- Keep each module specialized and small, and avoid cross-cutting concerns.
- Use Python 3.13 typing, four-space indentation, single quotes, 100-character lines, and no
  comment on the first line of a file. Run `uv run ruff check .` and `uv run ruff format --check .`.

## Paths

- pseval names the files inside a benchmark directory, and nothing else: the caller chooses every
  location. Never hardcode a root, a default output folder, or an environment variable.
- Every destination path is a required argument with no default. The one optional location is
  `load_benchmark(root=None)`, which means download from the Hugging Face Hub.
- A public entry point (exported from `pseval` or `pseval.preprocessing`) takes
  `str | pathlib.Path` and converts it once at its top with `pathlib.Path(...)`. Internal functions
  take `pathlib.Path` only.
- Name a path argument after what it points at: `path` for the one file a function reads or
  writes, `root` for a directory holding benchmarks, and a specific noun such as `generations` or
  `log_path` when a function takes several.

## Task Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| The split a model reads, its structural columns, and its prefixes: `Log`, `PrefixRef`, `PrefixBatch` | `src/pseval/log.py` |
| Model boundary: `Suffix`, `Forecast`, `SuffixModel`, `forecast_batches` and its forecast checks | [`src/pseval/model/AGENTS.md`](src/pseval/model/AGENTS.md) |
| Dataset specs, the benchmark directory format, its digest, loading, and the test set | [`src/pseval/benchmark/AGENTS.md`](src/pseval/benchmark/AGENTS.md) |
| Log filtering, the split, and builds | [`src/pseval/preprocessing/AGENTS.md`](src/pseval/preprocessing/AGENTS.md) |
| The flat arrays-with-offsets layout every vectorized forecast, pairing, and path uses | `src/pseval/ragged.py` |
| Artifact provenance (the model and digests an artifact comes from) and file digests (`digest`, `digest_files`) | `src/pseval/provenance.py` |
| Atomic Parquet artifact writing and reading and the prefix key columns, the base of every store; each store module owns its `SCHEMA` and passes it to both its writer and its reader | `src/pseval/artifact.py` |
| Test-split sampling and the generations file | [`src/pseval/generation/AGENTS.md`](src/pseval/generation/AGENTS.md) |
| Metric definitions, the vocabulary and `UNK`, Declare checks, and the signature kernel | [`src/pseval/metrics/AGENTS.md`](src/pseval/metrics/AGENTS.md) |
| The scores file, summaries, skill, and validation | [`src/pseval/scoring/AGENTS.md`](src/pseval/scoring/AGENTS.md) |

See [`README.md`](README.md) for the user-facing workflow.
