# Simplification report

A read-only review of the whole repository from four angles: reuse, simplification, efficiency
and altitude. Nothing was changed.

Several claims were spot-checked against the code and held up: the same offsets rebuilt in
`inputs.py`, `remaining_time_minutes` being an uncached property, `Log.suffix_length` having no
caller, the metric filters never being passed, and the eager digest in `Benchmark.__init__`. The
rest come from the review agents' reading and were not re-checked one by one.

The structural fixes in A remove most of the duplicated code reported in B to E, so they are
worth weighing first.

## A. Structural (altitude)

1. **One scoring-context object.** `vocabulary`, `declare`, `time_scale` and `device` are passed
   one by one through five places: `_Worker`, `_init_worker`, `initargs`, `score_batch` and
   `validate`. These are in `scoring/score.py:26-74,126-135`, `scoring/batch.py:18-26` and
   `scoring/validation.py:40-47`. `score_batch` also builds the `PathEmbedding` inline.
   - Fix: build one frozen `Scorer` (or context) once from a `Benchmark`, holding the vocabulary,
     the checker and the embedding. Workers receive it and `validate` takes it.
2. **The component registry is heavier than a fixed set of four.**
   `benchmark/components/base.py:9-36`, `components/__init__.py` and `benchmark.py:90-114` use an
   `__init_subclass__` registry, a side-effect import, and typed properties with
   `assert isinstance`.
   - Fix: an explicit `COMPONENTS` tuple loaded into typed attributes. This pairs with A1.
3. **"Fit on train only" is only a docstring promise.** `Component.fit` receives every split
   (`base.py:39-51`), and only `GenerationLimits` actually needs them all.
   - Fix: the generic `fit` takes only `train`, and `GenerationLimits` opts in to the other
     splits explicitly.
4. **`Log` is missing a batched way to locate prefixes.** The same prefix layout is derived three
   ways:
   - `Log._prefix_positions` (`log.py:229-242`)
   - `searchsorted` in `backoff_matching.py:40-43`
   - one `PrefixRef(length=1)` per case in `time_scale.py:37-43`

   Per-prefix accessors in `batch.py:81-92` then do repeated dict lookups and copies.
   - Fix: a public batched accessor, for example `prefix_positions()` returning case index,
     prefix length and suffix start/stop. `Log.suffix_length` (`log.py:224-227`) has no caller
     and can go.
5. **Column names are defined in several places.**
   - Reserved names are checked in both `Splits.__post_init__` and `log_store.write`.
   - `pipeline.py:34-44` keeps its own hardcoded canonical set.
   - `Log.core()` hardcodes the columns that scoring reads.
   - Fix: the `log` package declares these columns once and `Log.__init__` validates them.
6. **The JSON-to-tuple conversion is done by hand twice.** `Vocabulary.load` overrides
   `Component.load` only for this (`vocabulary.py:50-53`), and `recipe.py:108-122` does the same.
   - Fix: one dataclass decoder in `artifact` that converts fields by their annotated types.
7. **The benchmark package imports from metrics.** `time_scale.py:8,44` calls
   `metrics.signature.embedding.fit_time_scale`.
   - Fix: the component owns the fit formula, and metrics takes a plain float.
8. **The docs carry contracts that belong in the guides.**
   - The `benchmark`, `log`, `metrics` and `scoring` `AGENTS.md` files are one-line stubs.
   - `docs/` restates the split format, the reserved columns, the scored-prefix rules and the
     component list.
   - The `max_suffix_length` rule appears in four places.
   - Fix: write the stub guides, and have the docs link to them.

## B. Metrics

9. **The metric selection API is never used.** No caller passes `families`, `names` or `proper`
   (`metrics/base.py:64-126`), and `Metric.proper` is never read. The re-exports in
   `metrics/__init__.py` are also unused.
   - Fix: one ordered list of metrics.
   - The selection also cannot skip the expensive work, because `of_batch` computes every input
     before selecting.
10. **Metric objects are created per call.** They hold no state but are instantiated and
    re-sorted on every prefix (`base.py:123-126`).
    - Fix: plain registered functions or staticmethods, resolved once per batch.
11. **Two metric families are copied.**
    - `suffix_length.py` and `remaining_time.py` repeat the same CRPS / spread / PIT trio over a
      different extractor.
    - `activity.py` and `joint.py` repeat the kernel score over a different gram.
    - Fix: a factory for the scalar families and one kernel-score class.
12. **Remaining time is summed three times per prefix.** `Pairing.remaining_time_minutes`
    (`inputs.py:55`) is a plain `@property` that runs `fsum` over every sample, and three metrics
    read it.
    - Fix: `cached_property`, or compute it once per batch.
13. **CRPS does quadratic, repeated work.** It builds K×K difference matrices and computes the
    spread twice (`scoring_rules.py:13,24`).
    - Fix: the sorted O(K log K) formula, with the spread computed once.
14. **`inputs.py` repeats its offsets work.**
    - The group offsets are rebuilt three times per batch (`inputs.py:115,148,164`).
    - `_completed_traces` recomputes trace offsets that `ragged.gather` already returns
      (`gathered[::2]`).
15. **A new RNG is built per prefix for the PIT noise.** `np.random.default_rng(seed)` runs once
    per prefix (`inputs.py:168-171`).
    - Fix: hash the seed directly to a uniform value.

## C. Signature kernel

16. **`embed` and `embed_activities` duplicate their pipeline.** Both do the dedup, gather,
    ids/positions and count steps (`embedding.py:68-134`), and `_distinct` runs twice per batch
    as a Python loop.
    - Fix: one helper, with an optional time axis.
17. **The solver recomputes identical path pairs.** A pair that appears in several groups is
    solved once per group (`gram.py:42-57`). This matters most for the baselines, which copy
    train suffixes.
    - Fix: deduplicate the pairs across the batch before `pair_kernels`.
18. **The embedding pads every path to the longest suffix in the batch**
    (`embedding.py:87-89`).
    - Fix: bucket the suffixes by length.
    - `points` is also F-order before the gathers on the device.
19. **`gram.py:43-71` has two per-group Python loops** and builds `triu_indices` twice.

## D. Scoring path and I/O

20. **Activities are re-encoded on every prefix.**
    - `_pairing` (`batch.py:81-84`) re-encodes the prefix activities each time, which is
      quadratic in case length.
    - Sampled strings decoded from the Parquet dictionary (`generation/store.py:165-168`) are
      hashed back to codes.
    - Fix: encode the test log once per worker, and encode the dictionary once per block. These
      are the biggest efficiency wins.
21. **Workers receive the whole test log by pickle.** It is read with every column and pickled
    into each worker (`score.py:126-134`).
    - Fix: read only the needed columns, and send encoded numpy arrays.
22. **`Benchmark` hashes every split on construction** (`benchmark.py:35`), even for
    training-only use.
    - Fix: make the digest a `cached_property`.
23. **The generations digest runs serially before scoring** (`score.py:115`). It could run
    alongside scoring.
24. **`validate` repeats fixed work on every call.** It re-encodes the observed suffixes and
    recomputes their conformance and self-kernels each time (`validation.py:39-56`).
25. **The scores writer has a buffer it doesn't need.** `ScoresWriter` buffers blocks, and
    `ArtifactWriter._finish` exists only for it (`scoring/store.py:30-63`, `artifact.py:76-92`).
    The table is small.
    - Fix: write it once.
    - Minor: `sum(map(len, ...))` runs on every write.

## E. Smaller items

- **`ragged` duplication:**
  - Offsets are validated the same way in `forecast.py:56-64` and `log.py:88-100`. Fix:
    `ragged.check_offsets`.
  - `np.split(values, offsets[1:-1])` appears in `declare.py:38-40` and `inputs.py:165`. Fix:
    `ragged.split`.
  - Offsets are built by hand in `batch.py:95` and `split.py:124,132`.
- **`BackoffMatching`** (`backoff_matching.py`):
  - It has its own activity coding instead of `Vocabulary` (`:35-39`, `:63`).
  - It calls `train.activities()` twice and sorts strings with `np.unique`.
  - It does per-prefix pandas `iloc` work.
  - Its match cache is rebuilt for each batch.
  - Each new context starts its scan from all N train prefixes. Fix: index the train prefixes by
    context so lookups don't scan everything.
- **Baselines:** `unconditional.py` and `suffix_pool.py` draw and build one `Forecast` per prefix
  instead of per batch.
- **Time scale fit:** this can be
  `np.delete(train.inter_event_minutes(), train.case_offsets()[:-1])` (`time_scale.py:37-44`).
  That makes `Log.case_ids()` unused.
- **Provenance:** `model` and `benchmark` are optional but always set, and `_optional_digest` does
  nothing at runtime (`provenance.py`).
- **`forecast_batches`:** it takes `prefix_refs` that can be derived from `log`
  (`model/sampling.py:11`).
- **Preprocessing:**
  - `length_cutoff` has a single caller and could live inside `split_log`
    (`pipeline.py:59-69`).
  - `train_cases` is derived twice (`split.py:77,93`). Changing this changes which validation
    cases are drawn, so benchmarks would need regenerating.
  - The pipeline does about seven `groupby('case_id')` passes and computes case lengths and
    durations twice.
  - `assign(**{...})` can be a plain keyword call (`split.py:35`).
- **`log/store.py:56,68`:** splits are read and written outside `ArtifactWriter`/`ArtifactReader`.
  This is defensible because there is no fixed schema, but it should be documented as an
  intentional exception.
- **Unused public API:**
  - `@runtime_checkable` on `SuffixModel`
  - `Log.__len__`
  - `Forecast.__iter__`
  - `GenerationsReader.read`
  - `Summary.prefixes`, and the `summarize(names=)` argument, which always receives
    `metric_names()`
- **Generation decode:** it validates each `Forecast` again even though `generate` already
  checked the file.

## Where to start

1. A1 together with A2: one scoring context and an explicit component tuple.
2. A4: the batched prefix accessor on `Log`.
3. D20 and D21: encode once instead of per prefix. This is the largest speedup.
4. C17: deduplicate the solver pairs.
5. B9 to B12: a lighter metric registry, with the remaining-time sum cached.
6. D22: make the digest lazy.
