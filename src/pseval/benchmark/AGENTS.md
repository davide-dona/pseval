# Benchmark Guide

A benchmark is one dataset's directory: the splits a model learns from and is tested on, the
sample length cap, the scorer fitted on train, the spec it was built from, and the reference scores. This
package owns that format, writing and reading it, and nothing else names its files.

## Layout

| Module | Owns |
| --- | --- |
| `spec.py` | `DatasetSpec`, its JSON form: original log columns and every protocol constant. |
| `splits.py` | The split Parquet format: `write_split`, `read_split`, and `TestSet`, which reads the test split with its shortest scored prefix lengths. |
| `benchmark.py` | The directory format: `write`, `Benchmark`, `load_benchmark`, and the gated `read_test_set` and `reference_scores_path`. |

## Contracts

- A benchmark is one directory per dataset, named after it: the files of `_File` (three Parquet
  splits, `task.json`, `scorer.json`, `declare_hard.json`, `declare_soft.json`, and
  `spec.json`) and `reference_scores.parquet`. `_File` is private to `benchmark.py`: only
  `write` and `Benchmark` use it, and `preprocessing.build` hands the fitted pieces to `write`
  without naming a file.
- Every split stores the benchmark's `Provenance` in its metadata: the log's digest, read off
  the spec by `write`. The splits must hold the same provenance. The dataset name is the spec's
  `DatasetName`, which `Benchmark` reads from `spec.json`, and `load_benchmark` requires it to be
  the directory's name.
- The digest is `provenance.digest_files` over the `_File` members, computed at load, and is the
  `benchmark` digest of every generations and scores provenance. The reference scores sit outside
  it, since they are scored on the benchmark; their provenance names the digest, and `skill`
  requires it. Their generations are not kept, so their `generations` digest cannot be checked.
- A benchmark is never patched. Any change, a spec field, a metric, a filter, or a stored column,
  provenance, or file name, means rebuilding every benchmark with `build`, which also invalidates
  every scores file.
- `train`, `validation`, and `max_suffix_length` are public. The test split stays out of the `Benchmark`
  API: `read_test_set` is called only by `generation` and `scoring`, and `reference_scores_path`
  only by `build` and `skill`. Neither is exported from `pseval`; never expose either through a
  `Benchmark` attribute.
- Splits use the structural columns `pseval.log.Log` documents (`case_id`, `activity`, `resource`,
  `timestamp`, `inter_event_minutes`); every other column keeps its original log name, and
  `preprocessing.pipeline.read_original` refuses a log whose other columns clash with them. Only the test split stores `_shortest_prefix_length`, which `TestSet.read` turns into the
  scored prefixes; `read_split` drops it.
- A spec lives only in its benchmark, as `spec.json` with every field written, so the Hub is its
  one source. To change the protocol, edit the spec of the current release's benchmark and build
  from it.
- The Hub holds one tag per pseval release, and `load_benchmark` downloads the tag of the
  installed version.
