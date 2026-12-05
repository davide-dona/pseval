# Benchmark Guide

A benchmark is one directory: the three splits, the calibration fitted on train, the recipe it was built from, and its sample length cap. This package owns that format, the recipe, and the published benchmarks on the Hub. Its user-facing pages are [`docs/benchmarks.md`](../../../docs/benchmarks.md) and [`docs/custom-benchmarks.md`](../../../docs/custom-benchmarks.md).

## Layout

| Module | Owns |
| --- | --- |
| `recipe.py` | `Recipe`, `Source`, `Protocol`, `BenchmarkName`, and the recipe's JSON form. |
| `benchmark.py` | The directory format: `write`, `Benchmark`, and the gated `read_test_split`. |
| `calibration.py` | `Calibration`: the vocabulary, Declare model, and path embedding fitted on train, and their stored form. |
| `vocabulary.py` | `Vocabulary` and `UNK`. |
| `hub.py` | The Hugging Face Hub: its layout, downloads, and the maintainer's `upload`. Nothing else touches the network. |

## Contracts

- A benchmark directory holds exactly the `_File` members: three Parquet splits, `calibration.json`, `declare.json`, `recipe.json`, and `benchmark.json`. Only `benchmark.py` names them, and nothing scored on a benchmark is stored in it.
- Everything `Calibration` holds is fitted on train alone. The vocabulary is never seen by a model: any other activity is `UNK`, in the prefix, the observed suffix, and the samples alike. The Declare model only decides full conformance, and of the path embedding only the time scale is fitted.
- `Benchmark.from_directory` opens any directory. `Benchmark.from_hub` downloads one, requires it to hold exactly the `_File` members, and requires its recipe's name to match.
- The digest is `provenance.digest_files` over the `_File` members, and every generations and scores provenance names it.
- A benchmark is never patched: any change to its recipe, metrics, filters, or files means rebuilding every benchmark, which invalidates every scores file.
- `Recipe`, `Source`, and `Protocol` have no defaults, so `Recipe.load` requires every field and a stored recipe never takes a later value. A change to `Recipe`, `Source`, or `Protocol` updates `recipes/example.json` in the same change.
- The test split stays out of the `Benchmark` API: only `generation` and `scoring` call `read_test_split`, which `pseval` does not export. Never expose it through a `Benchmark` attribute.
- `write` stores `max_suffix_length`, the longest case over the three splits minus one, in `benchmark.json`, so `Benchmark` never reads the test split.
- Each split is a log file, written and read by `pseval.log.store`.
- The Hub repository holds one folder per published benchmark: the benchmark directory itself, named after it. `hub.upload` replaces one folder in one commit and leaves the others.
- Downloads read the Hub's latest commit; nothing pins one. A benchmark is published exactly when the Hub holds its folder, so its names are plain strings, and `Benchmark.from_hub` refuses a name with no folder. Comparability rests on the benchmark digest every generations and scores provenance names.
- Published recipes live only on the Hub, as each benchmark's `recipe.json`: git tracks only `recipes/example.json`. To publish, export the recipe with `Benchmark.from_hub(name).recipe.save(path)`, edit it, and run `uv run python -m scripts.publish`.
