# suffixeval

suffixeval is the evaluation protocol for suffix prediction, in two settings: a **point** model
predicts one suffix for each observed process prefix, and a **probabilistic** model samples several.
suffixeval scores them, owning everything that decides what a reported number means, from splits to
metrics. Training and selection belong to the model author.

Shared code works for any setting and never branches on one. `point` and `probabilistic` each hold
only what differs, their model interface, files and metrics, and never import each other.

A task is one event log's splits, recipe, and state fitted on train, `suffixeval.Task`. The
suffixeval benchmark is the collection of published tasks. Use "benchmark" only for that collection.

The repository is still under development, so any signature or public API can freely change. No need
to add retrocompatibility, published tasks will be regenerated from scratch once the protocol is
stable.

## Safety and Correctness

- Do not add tests unless Davide asks for them.
- Never expose a model to anything past a prefix's last event, and fit protocol state on the train
  split only.
- Keep each module specialized and small, and avoid cross-cutting concerns.
- Use Python 3.13 typing, four-space indentation, single quotes, 100-character lines, and no
  comment on the first line of a file. Run `uv run ruff check .` and `uv run ruff format --check .`.

## Public and Internal Code

- Two levels only. A name is public when an entry point lists it in `__all__` and `docs/` documents
  it. Write the docstring of a public name for users: it never names an internal module, helper, or
  constant. The entry points are `suffixeval`, `suffixeval.point`, `suffixeval.probabilistic` and
  `suffixeval.baselines`; users import from nothing deeper. Add a name or an entry point only for
  something a user does that the existing ones cannot.
- A leading underscore on a name, module or package marks it internal, and so is everything
  inside an internal namespace: `suffixeval._log.log.Log` is internal, `suffixeval.Log` is public.
- Implementation lives in `_` modules and packages. An entry point's `__init__.py` only re-exports
  public names, the one exception to importing modules rather than names, and lists them in
  `__all__`, which appears nowhere else.
- Library code imports `_` modules from anywhere in the library, never a name from an entry
  point. Scripts in `scripts/` may import internals.
- Inside a module, `_name` marks a helper or constant only that file uses.
- Export every class a public function, method or attribute hands to users; not `NewType` aliases.
- Review: a name in `__all__` is public, so ask whether the change breaks users and update
  `docs/`. A plain name in a `_` module is internal, so ask whether the library's callers still
  agree. A `_name` affects only its own file.

## Paths

- suffixeval names the files inside a task directory and the layout of its Hub repository, and
  nothing else: the caller chooses every location. Never hardcode a root, a default output folder,
  or an environment variable.
- Every destination path is a required argument with no default. The only location suffixeval does
  not take as an argument is the Hugging Face cache, reached by `Task.from_hub(name)`;
  every local task is opened or built through a required `directory`.
- A public function or method (see Public and Internal Code) takes `str | pathlib.Path` and
  converts it once at its top with `pathlib.Path(...)`. Internal functions take `pathlib.Path`
  only.
- Name a path argument after what it points at: `path` for the one file a function reads or
  writes, `directory` for one task directory, and a specific noun such as `generations` or
  `log_path` when a function takes several.

## Guide Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| A log, its cases and their Parquet format: `Log`, `Case`, `Prefix`, `Suffix`, `PrefixRef` | [`src/suffixeval/_log/AGENTS.md`](src/suffixeval/_log/AGENTS.md) |
| Point suffix prediction: `suffixeval.point`, its model interface, files and metrics | [`src/suffixeval/point/AGENTS.md`](src/suffixeval/point/AGENTS.md) |
| Probabilistic suffix prediction: `suffixeval.probabilistic`, its model interface, files, workers, metrics and signature and distance kernels | [`src/suffixeval/probabilistic/AGENTS.md`](src/suffixeval/probabilistic/AGENTS.md) |
| The model boundary both settings share: `PredictedSuffix`, `Answer`, `answer_batches` | [`src/suffixeval/_model/AGENTS.md`](src/suffixeval/_model/AGENTS.md) |
| Recipes, the task directory and its state fitted on train (metadata, vocabulary, Declare model), the statistics of its log, building and loading it, the Hub, and `scripts/publish.py` | [`src/suffixeval/_task/AGENTS.md`](src/suffixeval/_task/AGENTS.md) |
| Reading an original log, filtering, and splitting | [`src/suffixeval/_preprocessing/AGENTS.md`](src/suffixeval/_preprocessing/AGENTS.md) |
| Provenance and file digests | `src/suffixeval/_provenance.py` |
| Validation: a model asked and scored on the validation split, summarized in memory | `src/suffixeval/_validation.py` |
| Atomic Parquet artifacts of one row per prefix, appended to and read in batches of the caller's choosing, the one JSON format, and the prefix key columns; each store module owns its `SCHEMA` and how one item maps to one row, and passes the schema to both its writer and its reader | `src/suffixeval/_artifact.py` |
| Generation: the test prefixes and the write loop | [`src/suffixeval/_generation/AGENTS.md`](src/suffixeval/_generation/AGENTS.md) |
| What the metrics of both settings share: `MetricSet`, `ScoredPrefix`, the edit distance, the conformance check, and how metrics are named and grouped | [`src/suffixeval/_metrics/AGENTS.md`](src/suffixeval/_metrics/AGENTS.md) |
| Baseline models a model author compares with, `Unconditional` and `BackoffMatching`, both probabilistic, and the train suffixes they copy | `src/suffixeval/baselines/` (`_suffix_pool.py`, `_unconditional.py`, `_backoff_matching.py`) |
| `Score` and scoring answers against their observed suffixes, the scores file, and summaries | [`src/suffixeval/_scoring/AGENTS.md`](src/suffixeval/_scoring/AGENTS.md) |

User-facing documentation lives in [`docs/`](docs), linked from [`README.md`](README.md). A
change to the public API, the protocol, the task format, or a metric updates its page in the same
change; the docs explain usage and never restate the contracts of these guides.

- `docs/installation.md` covers requirements and setup, `docs/concepts/` what a reported number
  means, `docs/usage/` one short how-to guide per task a user does, and `docs/api/` the
  signatures of every public name, one page per entry point. A change to `__all__` or to a
  public signature updates `docs/api/`.
- Each fact has one page that owns it; every other page links there. `concepts/protocol.md` owns
  what is fitted on train, `concepts/tasks.md` the task format, `concepts/scoring.md` how scores
  are averaged and when results compare, and `concepts/metrics/` what each metric measures, one
  page per setting and metric group, the part of a name before `/`.
