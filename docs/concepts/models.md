# Models

A model is any object with the one method its setting calls; it does not subclass anything, and
you train it however you like.

| Setting | Method | Returns per prefix | Protocol |
| --- | --- | --- | --- |
| Point | [`predict`](#the-predict-method) | One suffix, a `point.Prediction` | `point.SuffixModel` |
| Probabilistic | [`sample`](#the-sample-method) | `num_samples` suffixes, a `probabilistic.Forecast` | `probabilistic.SuffixModel` |

The protocols serve type annotations and `isinstance` checks. A model with both methods can be
evaluated in both settings.

## What a model reads

A model may learn from `task.train` and select itself on `task.validation`, both
`suffixeval.Log` objects. The test split is never handed to a model whole: `generate` passes
it only the prefixes it is asked about, never an event past a prefix's last.

`log.cases` holds the log's cases, each a `suffixeval.Case`, in the order of case start. A case
holds:

- `case_id`;
- `timestamps`, `activities`, and `resources`, one array each in time order, the timestamps as
  naive UTC `datetime64[ns]`, from which a model can extract calendar features such as the hour
  or the weekday;
- `inter_event_minutes`, derived from the timestamps: the minutes before each event, zero at the
  first, the unit a model samples times in;
- `attributes`, the case attributes the recipe names in `Source.case_columns`, by name;
- `event_attributes`, every other column of the original log, by name, one array each.

`len(case)` is its number of events. The arrays are read-only.

`task.max_suffix_length` is the most events one sample may hold. It is the longest suffix of a
train case (see [Protocol](protocol.md#what-is-fitted-on-train)), so a model that ends samples on
its own rarely reaches it.

## The `predict` method

```python
def predict(self, prefixes: Sequence[suffixeval.Prefix]) -> list[point.Prediction]: ...
```

`prefixes` holds a batch of observed prefixes, and the method returns one `point.Prediction` per
prefix, in batch order. `point.Prediction(prefix_ref, suffix)` takes the prefix's name,
`suffixeval.PrefixRef.of(prefix)`, and a `suffixeval.PredictedSuffix`. The suffix follows the
same rules as a sample below.

## The `sample` method

```python
def sample(
    self, prefixes: Sequence[suffixeval.Prefix], num_samples: int
) -> list[probabilistic.Forecast]: ...
```

`prefixes` holds a batch of observed prefixes. A `suffixeval.Prefix` is a `Case` cut after its
first events: it holds the case's id, start, and attributes, and only the events up to its last.
`suffixeval.PrefixRef.of(prefix)` names it by its `case_id` and `length`.

The method returns one `probabilistic.Forecast` per prefix, in batch order, each holding exactly
`num_samples` samples. A sample is a sequence of activity names, each with the minutes elapsed
since the previous event; the first sample event counts from the prefix's last event. Times must
be finite and non-negative.

The model owns its randomness: `sample` takes no seed, so seed the model's generator when you
build it.

## Building a forecast

Two constructors cover the usual sampler shapes:

- `probabilistic.Forecast(prefix_ref, suffixes)` takes separately built
  `suffixeval.PredictedSuffix(activities, inter_event_minutes)` samples.
- `probabilistic.Forecast.from_padded(prefix_ref, activities, inter_event_minutes, lengths)` takes
  `[K, L]` padded arrays from a batched sampler, with `lengths[k]` events kept in row `k`.

`PredictedSuffix` is another name for `suffixeval.Suffix`, the type of an observed suffix too: the
name says the suffix was predicted by a model rather than read from the log.

## Activities unseen in train

suffixeval scores against the activities of the train split. Any other activity, observed in test
or predicted by a model, is scored as one unknown activity, `UNK`.

`task.vocabulary`, a `suffixeval.Vocabulary`, codes them: `vocabulary.names` lists the train
activities, sorted, then `UNK`, and `vocabulary.encode(names)` maps an array of activity names to
their positions in that list, any other name to the position of `UNK`. A model may code its
activities with it, so it tells apart exactly the activities scoring does.

## Baselines

`suffixeval.baselines` holds two probabilistic models to report beside your own. They read the
task's train split and are ordinary models, generated and scored exactly like yours (see [Compare
with baselines](../usage/compare-with-baselines.md)).

`Unconditional` ignores the prefix: each sample is the observed suffix of a train prefix drawn
uniformly from all of them, so its forecast is the marginal suffix distribution over train. A
model that does not beat it has learned nothing from the prefix.

`BackoffMatching` conditions on the prefix's most recent activities: each sample is the observed
suffix of a train prefix whose last `k` activities equal the prefix's last `k`, drawn uniformly
from all of them. It takes `k` as large as it can, starting from the whole prefix and dropping
the oldest activity until at least `min_matches` train prefixes match. When not even the last
activity matches that many, it samples like `Unconditional`. A model that does not beat it
learns little beyond the recent order of activities.
