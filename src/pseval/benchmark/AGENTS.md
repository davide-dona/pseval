# Benchmark Guide

A benchmark is one directory: the three splits, the scorer fitted on train, the recipe it was built from, and its sample length cap. This package owns that format, the recipe, and the published benchmarks on the Hub. Its user-facing pages are [`docs/benchmarks.md`](../../../docs/benchmarks.md) and [`docs/custom-benchmarks.md`](../../../docs/custom-benchmarks.md).

## Layout

| Module | Owns |
| --- | --- |
| `recipe.py` | `Recipe`, `Source`, `Protocol`, `BenchmarkName`, and the recipe's JSON form. |
| `splits.py` | The split Parquet format: `write_split` and `read_split`. |
| `benchmark.py` | The directory format: `write`, `Benchmark`, and the gated `read_test_split`. |
| `hub.py` | The Hugging Face Hub: its layout, downloads, and the maintainer's `upload`. Nothing else touches the network. |

## Contracts

- A benchmark directory holds exactly the `_File` members: three Parquet splits, `scorer.json`, `declare.json`, `recipe.json`, and `benchmark.json`. Only `benchmark.py` names them, and nothing scored on a benchmark is stored in it.
- `Benchmark.from_directory` opens any directory. `Benchmark.from_hub` downloads one, requires it to hold exactly the `_File` members, and requires its recipe's name to match.
- The digest is `provenance.digest_files` over the `_File` members, and every generations and scores provenance names it.
- A benchmark is never patched: any change to its recipe, metrics, filters, or files means rebuilding every benchmark, which invalidates every scores file.
- `Recipe.load` requires every field, so a stored recipe never takes a later default. A change to `Recipe`, `Source`, or `Protocol` updates `recipes/example.json` in the same change.
- The test split stays out of the `Benchmark` API: only `generation` and `scoring` call `read_test_split`, which `pseval` does not export. Never expose it through a `Benchmark` attribute.
- `write` stores `max_suffix_length`, the longest case over the three splits minus one, in `benchmark.json`, so `Benchmark` never reads the test split.
- Every split holds one row per case, in log order, and only `splits.py` names its columns:
    1. `case_id`, `shortest_prefix_length`, `case_start`, then the `Source.case_columns`;
    2. `events`, a list of structs with the event columns of `pseval.log.Log`.

    `splits.check_case_columns` refuses a case column named `shortest_prefix_length` or `events`.
- The Hub repository holds one folder per published benchmark: the directory as `benchmark/`, with `reference_scores.parquet` beside it. `hub.upload` replaces one folder in one commit and leaves the others.
- Downloads read the Hub's latest commit; nothing pins one. A benchmark is published exactly when the Hub holds its folder, so its names are plain strings, and `Benchmark.from_hub` and `published_reference` refuse a name with no folder. Comparability rests on the benchmark digest every generations and scores provenance names.
- Published recipes live only on the Hub, as each benchmark's `recipe.json`: git tracks only `recipes/example.json`. To publish, export the recipe with `Benchmark.from_hub(name).recipe.save(path)`, edit it, and run `uv run python -m scripts.publish`.
