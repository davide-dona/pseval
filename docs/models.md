# Models

A model is any object with a `sample` method that continues observed prefixes; it does not
subclass anything. pseval calls only `sample`, and you train the model however you like.

## What a model reads

A model may learn from `benchmark.train` and select itself on `benchmark.validation`, both
`pseval.Log` objects. The test split is never handed to a model whole: `pseval.generate` passes
it only the prefixes it is asked about, never an event past a prefix's last.

`benchmark.max_suffix_length` is the most events one sample may hold. It equals the longest
suffix any kept case can have, so a model that ends samples on its own rarely reaches it.

## The `sample` method

```python
def sample(self, prefixes: pseval.PrefixBatch, num_samples: int) -> list[pseval.Forecast]: ...
```

`prefixes` holds a batch of observed prefixes. `prefixes.prefix_refs[i]` names prefix `i` (its
case and length), and `prefixes[i]` returns its events as a DataFrame with the columns
`case_id`, `activity`, `resource`, `timestamp`, `inter_event_minutes`, and every other column of
the original log.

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
