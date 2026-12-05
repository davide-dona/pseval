# Benchmark Guide

A benchmark is one directory: the three splits, the recipe it was built from, and the components fitted on the splits. This package owns creating and loading that directory, the recipe, and the published benchmarks on the Hub. Its user-facing pages are [`docs/benchmarks.md`](../../../docs/benchmarks.md) and [`docs/custom-benchmarks.md`](../../../docs/custom-benchmarks.md).

## Layout

| Module | Owns |
| --- | --- |
| `recipe.py` | `Recipe`, `Source`, `Protocol`, `BenchmarkName`, and the recipe's JSON form. |
| `splits.py` | `Splits`, the three splits as `Log`s, and `Split`, their file names. |
| `components/base.py` | `Component`, one fitted file of a benchmark (`FILE`, `fit`, `save`, `load`), and the `REGISTRY` of every component. |
| `components/` | Each component in its own module. `Recipe` is stored but not fitted, so it is no `Component` and stays beside `benchmark.py`. |
| `components/vocabulary.py` | `Vocabulary` and `UNK`. |
| `components/declare.py` | `DeclareModel`, the Declare model mined on train, and its checker. |
| `components/time_scale.py` | `TimeScale`, the path embedding's time scale fitted on train. |
| `components/generation_limits.py` | `GenerationLimits`, what a sampled suffix may hold. |
| `benchmark.py` | `files`, `create`, `Benchmark`, and the gated `read_test_split`. |
| `hub.py` | The Hugging Face Hub: its layout, downloads, and the maintainer's `upload`. Nothing else touches the network. |

## Contracts

- Defining a `Component` subclass with a `FILE` registers it; `pseval.benchmark.components` imports every component module, so the registry is full whenever the package is imported. A new component is one subclass in its own module, imported there, and a typed `Benchmark` property.
- Every `fit` takes the `Splits` and the `Protocol`, so `create` fits the registry in one loop. A component fitted on train reads `splits.train` alone. `GenerationLimits` is the only component read off every split, and holds only `max_suffix_length`, the longest case minus one, so `Benchmark` never reads the test split to check a forecast.
- A component is a dataclass stored as the JSON of its fields, in `artifact.write_json`'s one format, unless it overrides `save` and `load`: `DeclareModel` uses declarray's own format. Components stay atomic: no composite groups them, and the `PathEmbedding` is assembled by scoring from the vocabulary and the time scale, not fitted.
- `benchmark.files()` is the one list of the directory layout: the `Split` members, `Recipe.FILE`, and every `REGISTRY` file. Nothing scored on a benchmark is stored in it.
- `create` fits every component before creating the directory, then writes them. It is the only writer of a benchmark directory.
- `Benchmark.from_directory` opens any directory. `Benchmark.from_hub` downloads one, requires it to hold exactly `files()`, and requires its recipe's name to match.
- The digest is `provenance.digest_files` over `files()`, and every generations and scores provenance names it.
- The vocabulary, the Declare model, and the time scale are pickled to every scoring worker. `DeclareModel.checker` is built lazily on first use, and travels with the model if it was already built.
- A benchmark is never patched: any change to its recipe, metrics, filters, or files means rebuilding every benchmark, which invalidates every scores file.
- `Recipe`, `Source`, and `Protocol` have no defaults, so `Recipe.load` requires every field and a stored recipe never takes a later value. A change to `Recipe`, `Source`, or `Protocol` updates `recipes/example.json` in the same change.
- The test split stays out of the `Benchmark` API: only `generation` and `scoring` call `read_test_split`, which `pseval` does not export. Never expose it through a `Benchmark` attribute.
- Each split is a log file, written and read by `pseval.log.store`.
- The Hub repository holds one folder per published benchmark: the benchmark directory itself, named after it. `hub.upload` replaces one folder in one commit and leaves the others.
- Downloads read the Hub's latest commit; nothing pins one. A benchmark is published exactly when the Hub holds its folder, so its names are plain strings, and `Benchmark.from_hub` refuses a name with no folder. Comparability rests on the benchmark digest every generations and scores provenance names.
- Published recipes live only on the Hub, as each benchmark's `recipe.json`: git tracks only `recipes/example.json`. To publish, export the recipe with `Benchmark.from_hub(name).recipe.save(path)`, edit it, and run `uv run python -m scripts.publish`.
