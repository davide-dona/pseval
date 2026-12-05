# Models

A model is any object with a `sample` method that continues observed prefixes; it does not
subclass anything. pseval calls only `sample`, and you train the model however you like.
`pseval.SuffixModel` is the protocol that method satisfies, for type annotations and
`isinstance` checks.

## What a model reads

A model may learn from `benchmark.train` and select itself on `benchmark.validation`, both
`pseval.Log` objects. The test split is never handed to a model whole: `pseval.generate` passes
it only the prefixes it is asked about, never an event past a prefix's last.

A `Log` holds two tables:

- `log.cases()` has one row per case, in the order of case start: `case_id`, `case_start` (the
  timestamp of the case's first event), and the case attributes the recipe names in
  `Source.case_columns`.
- `log.events()` has one row per event, each case's events consecutive and in time order:
  `activity`, `resource`, `inter_event_minutes`, and every other column of the original log. It
  holds no `case_id` and no timestamp: an event's time is its case's `case_start` plus the
  inter-event minutes up to and including it, 0 on the first event.

`log.case_offsets()` links them: the events of case `i` are the rows `case_offsets()[i]` to
`case_offsets()[i + 1]` of `events()`. `log.activities()` and `log.inter_event_minutes()` return
the two event columns every model uses as arrays in the same row order.

`benchmark.generation_limits`, a `pseval.GenerationLimits`, says what a sample may hold. Its
`max_suffix_length` is the most events one sample may hold. It is the longest case in
the benchmark minus one, the longest suffix any case has, so a model that ends samples on its
own rarely reaches it.

## The `sample` method

```python
def sample(self, prefixes: pseval.PrefixBatch, num_samples: int) -> list[pseval.Forecast]: ...
```

`prefixes` holds a batch of observed prefixes. `prefixes.prefix_refs[i]` names prefix `i`, a
`pseval.PrefixRef` holding its `case_id` and `length`, `prefixes.cases.iloc[i]` is its case row, with the columns of `log.cases()`,
and `prefixes[i]` returns its events as a DataFrame with the columns of `log.events()`.

The method returns one `pseval.Forecast` per prefix, in batch order, each holding exactly
`num_samples` samples. A sample is a sequence of activity names, each with the minutes elapsed
since the previous event; the first sample event counts from the prefix's last event. Times must
be finite and non-negative.

The model owns its randomness: `sample` takes no seed, so seed the model's generator when you
build it.

## Building a forecast

Two constructors cover the usual sampler shapes:

- `pseval.Forecast.from_suffixes(prefix_ref, suffixes)` gathers separately built
  `pseval.Suffix(activities, inter_event_minutes)` samples.
- `pseval.Forecast.from_padded(prefix_ref, activities, inter_event_minutes, lengths)` takes
  `[K, L]` padded arrays from a batched sampler, with `lengths[k]` events kept in row `k`.

Both accept `truncated`, one flag per sample, for samples the model closed at the length cap
without ending them.

## Activities unseen in train

pseval scores against the activities of the train split. Any other activity, observed in test
or sampled by a model, is scored as one unknown activity, `UNK`.

`benchmark.vocabulary`, a `pseval.Vocabulary`, holds them: `vocabulary.names` lists the train
activities, sorted, then `UNK`, and `vocabulary.encode(names)` maps an array of activity names to
their positions in that list, any other name to the position of `UNK`. A model may use it as its
own activity vocabulary, so it tells apart exactly the activities scoring does.

## Baselines

`pseval.baselines` holds models to report beside your own. They take the benchmark and read its
train split. They are ordinary models: generate
and score them exactly like yours.

`Unconditional` ignores the prefix: each sample is the observed suffix of a train prefix drawn
uniformly from all of them, so its forecast is the marginal suffix distribution over train. A
model that does not beat it has learned nothing from the prefix.

`BackoffMatching` conditions on the prefix's most recent activities: each sample is the observed
suffix of a train prefix whose last `k` activities equal the prefix's last `k`, drawn uniformly
from all of them. It takes `k` as large as it can, starting from the whole prefix and dropping
the oldest activity until at least `min_matches` train prefixes match. When not even the last
activity matches that many, it samples like `Unconditional`. A model that does not beat it
learns little beyond the recent order of activities.

```python
from pseval import baselines

baseline = baselines.Unconditional(benchmark, seed=0)
# or: baselines.BackoffMatching(benchmark, min_matches=10, seed=0)
generations = pseval.generate(
    model=baseline,
    benchmark=benchmark,
    path='unconditional_generations.parquet',
    model_name='unconditional',
)
pseval.score(generations, benchmark, path='unconditional_scores.parquet')
```
