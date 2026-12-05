# Simplification report

A read-only review of the whole repository from four angles: reuse, simplification, efficiency
and altitude. Nothing was changed.

Every finding was re-checked against the code after `e7d3fae` (the move into internal `_`
modules; the paths below are the original ones, before the leading underscore) and given one
verdict:

- **No longer true**: the code has changed and the finding no longer holds, or only a small part
  of it does.
- **Worth doing**: it improves design, safety, or readability, or deletes code.
- **Medium value**: true, but the gain is small or depends on other changes or on profiling.
- **Not worth it**: true, but the gain is negligible next to the signature kernel solve, or the
  fix makes the code harder to read.

## A. Structural (altitude)

1. **One scoring-context object.** `vocabulary`, `declare`, `time_scale` and `device` are passed
   one by one through five places: `_Worker`, `_init_worker`, `initargs`, `score_batch` and
   `validate`. These are in `scoring/score.py:26-74,126-135`, `scoring/batch.py:18-26` and
   `scoring/validation.py:40-47`. `score_batch` also builds the `PathEmbedding` inline.
   - Fix: build one frozen `Scorer` (or context) once from a `Benchmark`, holding the vocabulary,
     the checker and the embedding. Workers receive it and `validate` takes it.
   - **Verdict: worth doing.** Still true, and the biggest readability win.
2. **The component registry is heavier than a fixed set of four.**
   `benchmark/components/base.py:9-36`, `components/__init__.py` and `benchmark.py:90-114` use an
   `__init_subclass__` registry, a side-effect import, and typed properties with
   `assert isinstance`.
   - Fix: an explicit `COMPONENTS` tuple loaded into typed attributes. This pairs with A1.
   - **Verdict: medium value.** It works, and the `component()` free function keeps `declare` and
     `time_scale` out of the public `Benchmark`. Worth doing mainly together with A1.
3. **"Fit on train only" is only a docstring promise.** `Component.fit` receives every split
   (`base.py:39-51`), and only `GenerationLimits` actually needs them all.
   - Fix: the generic `fit` takes only `train`, and `GenerationLimits` opts in to the other
     splits explicitly.
   - **Verdict: worth doing.** It turns a protocol rule from `AGENTS.md` into a guard.
4. **`Log` is missing a batched way to locate prefixes.** The same prefix layout is derived three
   ways:
   - `Log._prefix_positions` (`log.py:229-242`)
   - `searchsorted` in `backoff_matching.py:40-43`
   - one `PrefixRef(length=1)` per case in `time_scale.py:37-43`

   Per-prefix accessors in `batch.py:81-92` then do repeated dict lookups and copies.
   - Fix: a public batched accessor, for example `prefix_positions()` returning case index,
     prefix length and suffix start/stop. `Log.suffix_length` (`log.py:224-227`) has no caller
     and can go.
   - **Verdict: medium value.** `Log.suffix_length` is gone. The time scale fix in E removes the
     third derivation, and D20 changes the per-prefix accessors, so little is left after those.
7. **The benchmark package imports from metrics.** `time_scale.py:8,44` calls
   `metrics.signature.embedding.fit_time_scale`.
   - Fix: the component owns the fit formula, and metrics takes a plain float.
   - **Verdict: worth doing.** Cheap, and best done together with the time scale fit in E.

## C. Signature kernel

16. **`embed` and `embed_activities` duplicate their pipeline.** Both do the dedup, gather,
    ids/positions and count steps (`embedding.py:68-134`), and `_distinct` runs twice per batch
    as a Python loop.
    - plan a clean refactor of the embedding pipeline!

17. **The solver recomputes identical path pairs.** A pair that appears in several groups is
    solved once per group (`gram.py:42-57`). This matters most for the baselines, which copy
    train suffixes.
    - Fix: deduplicate the pairs across the batch before `pair_kernels`.
    - **Verdict: medium value.** It mostly helps the baselines. Profile before changing it.

## D. Scoring path and I/O

20. **Activities are re-encoded on every prefix.**
    - `_pairing` (`batch.py:81-84`) re-encodes the prefix activities each time, which is
      quadratic in case length.
    - Sampled strings decoded from the Parquet dictionary (`generation/store.py:165-168`) are
      hashed back to codes.
    - Fix: encode the test log once per worker, and encode the dictionary once per block. These
      are the biggest efficiency wins.
    - **Verdict: worth doing.** Encoding the test log once and slicing codes is simpler than
      encoding per prefix. The claim that it is the biggest speedup was never profiled.
25. **The scores writer has a buffer it doesn't need.** `ScoresWriter` buffers blocks, and
    `ArtifactWriter._finish` exists only for it (`scoring/store.py:30-63`, `artifact.py:76-92`).
    The table is small.
    - Fix: write it once.
    - Minor: `sum(map(len, ...))` runs on every write.
    - **Verdict: worth doing.** It deletes the buffer and the `_finish` hook.

## E. Smaller items

- **`ragged` duplication:**
  - Offsets are validated the same way in `forecast.py:56-64` and `log.py:88-100`. Fix:
    `ragged.check_offsets`. **Verdict: not worth it.** The two check different invariants: a case
    needs at least one event, while a sample may be empty.
  - `np.split(values, offsets[1:-1])` appears in `declare.py:38-40` and `inputs.py:165`. Fix:
    `ragged.split`. **Verdict: not worth it.** A helper for a one-liner used twice.
  - Offsets are built by hand in `batch.py:95` and `split.py:124,132`. **Verdict: not worth
    it.** These append one offset; they do not rebuild offsets from lengths.
- **`BackoffMatching`** (`backoff_matching.py`):
  - It has its own activity coding instead of `Vocabulary` (`:35-39`, `:63`).
  - It calls `train.activities()` twice and sorts strings with `np.unique`.
  - It does per-prefix pandas `iloc` work.
  - Its match cache is rebuilt for each batch.
  - Each new context starts its scan from all N train prefixes. Fix: index the train prefixes by
    context so lookups don't scan everything.
  - **Verdict: medium value.** Using `benchmark.vocabulary` and keeping the match cache on `self`
    are cheap and cleaner. The context index is not worth it: generation runs once.
- **Baselines:** `unconditional.py` and `suffix_pool.py` draw and build one `Forecast` per prefix
  instead of per batch.
- **Time scale fit:** this can be
  `np.delete(train.inter_event_minutes(), train.case_offsets()[:-1])` (`time_scale.py:37-44`).
  That makes `Log.case_ids()` unused. **Verdict: worth doing.** Shorter code, and pairs with A7.
- **Provenance:** `model` and `benchmark` are optional but always set, and `_optional_digest` does
  nothing at runtime (`provenance.py`). **Verdict: worth doing.** A small cleanup.
- **`forecast_batches`:** it takes `prefix_refs` that can be derived from `log`
  (`model/sampling.py:11`). **Verdict: worth doing.** Both callers pass `log.prefix_refs()`.
- **Preprocessing:**
  - `assign(**{...})` can be a plain keyword call (`split.py:35`). **Verdict: worth doing.** A
    trivial style fix.
- **`log/store.py:56,68`:** splits are read and written outside `ArtifactWriter`/`ArtifactReader`.
  This is defensible because there is no fixed schema, but it should be documented as an
  intentional exception. **Verdict: medium value.** One line in the log guide, best done with A8.
