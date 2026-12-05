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

- pseval names the files inside a benchmark directory and the layout of its Hub repository, and
  nothing else: the caller chooses every location. Never hardcode a root, a default output folder, or an environment variable.
- Every destination path is a required argument with no default. The only location pseval does
  not take as an argument is the Hugging Face cache, reached by `Benchmark.from_hub(name)`;
  every local benchmark is opened or built through a required `directory`.
- A public entry point (exported from `pseval`, `pseval.preprocessing`, or `pseval.baselines`) takes
  `str | pathlib.Path` and converts it once at its top with `pathlib.Path(...)`. Internal functions
  take `pathlib.Path` only.
- Name a path argument after what it points at: `path` for the one file a function reads or
  writes, `directory` for one benchmark directory, and a specific noun such as `generations` or
  `log_path` when a function takes several.

## Task Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| A log and its Parquet format: `Log`, `PrefixRef`, `PrefixBatch` | [`src/pseval/log/AGENTS.md`](src/pseval/log/AGENTS.md) |
| The model boundary: `Suffix`, `Forecast`, `SuffixModel`, `forecast_batches` | [`src/pseval/model/AGENTS.md`](src/pseval/model/AGENTS.md) |
| Recipes, the benchmark directory and its components, creating and loading it, the Hub, and `scripts/publish.py` | [`src/pseval/benchmark/AGENTS.md`](src/pseval/benchmark/AGENTS.md) |
| Reading an original log, filtering, splitting, and building | [`src/pseval/preprocessing/AGENTS.md`](src/pseval/preprocessing/AGENTS.md) |
| The flat arrays-with-offsets layout | `src/pseval/ragged.py` |
| Provenance and file digests | `src/pseval/provenance.py` |
| Atomic Parquet artifacts, the one JSON format, and the prefix key columns; each store module owns its `SCHEMA` and passes it to both its writer and its reader | `src/pseval/artifact.py` |
| Generation and the generations file | [`src/pseval/generation/AGENTS.md`](src/pseval/generation/AGENTS.md) |
| Metrics, Declare checks, and the signature kernel | [`src/pseval/metrics/AGENTS.md`](src/pseval/metrics/AGENTS.md) |
| Baseline models a model author compares with, `Unconditional` and `BackoffMatching`, and the train suffixes they copy | `src/pseval/baselines/` (`suffix_pool.py`, `unconditional.py`, `backoff_matching.py`) |
| Scoring a batch of forecasts, the scores file, summaries, and validation | [`src/pseval/scoring/AGENTS.md`](src/pseval/scoring/AGENTS.md) |

User-facing documentation lives in [`docs/`](docs), linked from [`README.md`](README.md). A
change to the public API, the protocol, or the benchmark format updates its page in the same
change; the docs explain usage and never restate the contracts of these guides.
