# Benchmark Guide

A benchmark is one directory: the splits a model learns from and is tested on, the scorer fitted
on train, the recipe it was built from, and the reference scores. This
package owns that format, writing and reading it, the recipe, and reaching the published
benchmarks on the Hub; nothing else names its files. The user-facing side is documented in
[`docs/benchmarks.md`](../../../docs/benchmarks.md) and
[`docs/custom-benchmarks.md`](../../../docs/custom-benchmarks.md).

## Layout

| Module | Owns |
| --- | --- |
| `recipe.py` | `Recipe` (`name`, `source`, `protocol`), `Source` (how to read the original log), `Protocol` (every protocol constant), `BenchmarkName`, `log_digest`, and the recipe's strict JSON form. |
| `splits.py` | The split Parquet format and its column names: `write_split` and `read_split`, the same for all three splits. |
| `benchmark.py` | The directory format: `write`, `Benchmark` with `from_directory` and `from_hub`, and the gated `read_test_split` and `reference_scores_path`. |
| `hub.py` | The Hugging Face Hub: the repository, the pinned commit, `Published`, the pinned digests, `download`, and `expected_digest`. Nothing else touches the network. |

## Contracts

- A benchmark is one directory: the files of `_File` (three Parquet splits, `scorer.json`, `declare_hard.json`, `declare_soft.json`, and `recipe.json`) and
  `reference_scores.parquet`. `_File` is private to `benchmark.py`: only `write` and `Benchmark`
  use it, and `preprocessing.build` hands the fitted pieces to `write` without naming a file.
- Hub and local are two entry points over one directory format. `Benchmark.from_directory`
  opens any directory and checks no name. `Benchmark.from_hub` downloads through `hub.download`,
  opens the directory, and requires its recipe to carry the requested name and its digest to
  equal the one `hub` pins for it. Every location is
  a required argument except the Hub cache, which `huggingface_hub` owns.
- The recipe is the stored record of how a benchmark was made, so this package owns it and
  `preprocessing` only consumes it. `Recipe`, `Source`, `Protocol`, and `log_digest` are public
  through `pseval`, beside `Benchmark`, whose `recipe` returns one. `log_digest` is the one way to
  digest an original log: users fill `Source.log_digest` with it and `build` checks the log with
  it.
- `recipe.json` is what the build was asked; everything derived from it is either stored in its
  own file or derived again at load. `Recipe.load` requires every field of every object:
  dataclass defaults serve Python construction only, so a stored recipe never takes a later
  release's default.
- `max_suffix_length` is derived, not stored: the longest case over the three splits minus one.
  `Benchmark` reads the test split to compute it, and only that integer leaves it.
- Every split stores the benchmark's `Provenance` in its metadata: the log's digest, read off
  `recipe.source` by `write`. The splits must hold the same provenance.
- The digest is `provenance.digest_files` over the `_File` members, computed at load, and is the
  `benchmark` digest of every generations and scores provenance. The reference scores sit outside
  it, since they are scored on the benchmark; their provenance names the digest, and `skill`
  requires it. Their generations are not kept, so their `generations` digest cannot be checked.
- A benchmark is never patched. Any change, a recipe field, a metric, a filter, or a stored
  column, provenance, or file name, means rebuilding every benchmark with `build`, which also
  invalidates every scores file.
- `train`, `validation`, `max_suffix_length`, `scorer`, and `recipe` are public. The test split
  stays out of the `Benchmark` API: `read_test_split` is called only by `generation` and
  `scoring`, and `reference_scores_path` only by `build` and `skill`. Neither is exported from
  `pseval`; never expose either through a `Benchmark` attribute.
- All three splits share one schema, one row per case in log order, and `splits.py` alone names
  its columns: `case_id`, then `shortest_prefix_length`, then the recipe's `Source.case_columns`
  under their original names, then `events`, a list of structs holding the case's events with
  the event columns `pseval.log.Log` documents. It maps one to one onto `Log`: the case columns
  are `cases()`, the list offsets `case_offsets()`, the list values `events()`, and
  `shortest_prefix_length` is `shortest_prefix_lengths()`. `splits.check_case_columns` refuses a
  case column named `shortest_prefix_length` or `events`, and `write` calls it before creating
  the directory.
- A recipe lives in its benchmark, as `recipe.json`, so the Hub is the one source of the
  published recipes. To change the protocol, edit the recipe of the current release's benchmark
  and build from it.
- Each pseval release pins one Hub commit, `hub._REVISION`, and the digest of every `Published`
  benchmark at it, `hub._DIGESTS`. The code never reads a tag or the installed version, so a dev
  install opens the benchmarks its checkout pins. Both start unset until the first upload, and
  `from_hub` refuses an unpinned release before reaching the network.
- To publish: build every `Published` benchmark, read each
  `Benchmark.from_directory(directory).digest`, upload the folder with
  `huggingface_hub.HfApi().upload_folder`, write the returned `CommitInfo.oid` into `_REVISION`
  and the digests into `_DIGESTS`, then release. A Hub tag is an optional label for readers. A
  release whose benchmarks and reference scores stay valid keeps the pins.
