# Save and load results

The examples use the probabilistic setting. `suffixeval.point` has the same functions and readers;
its generations file holds one `point.Prediction` per prefix. A reader refuses a file of the other
setting.

An evaluation on test leaves two files, both Parquet: the generations file, which holds the
model's samples, and the scores file, which holds their metrics. You choose where each is
written, and suffixeval reads both back.

## The generations file

`probabilistic.generate` writes one forecast per scored test prefix to the `path` you give it, and
returns that path. A forecast holds the prefix it answers, its `PrefixRef`, and its samples. An
existing file is replaced only once generation succeeds, so a failed run leaves it as it was.

`probabilistic.GenerationsReader` reads the file back. `batches` decodes it a batch of forecasts at
a time, in file order, so a large file never sits in memory whole:

```python
with probabilistic.GenerationsReader('generations.parquet') as reader:
    print(reader.provenance.model, reader.num_prefixes)
    for batch in reader.batches(256):
        for forecast in batch:
            print(forecast.prefix_ref, forecast.lengths)
```

`reader.read()` decodes the whole file at once instead. Each forecast iterates over its samples,
each a `suffixeval.PredictedSuffix` with `activities` and `inter_event_minutes` (see
[Models](../concepts/models.md#building-a-forecast)). The file stores the times in float32 to stay
small, so a time read back can differ from the sampled one by a relative rounding error below 1e-7.

## The scores file

`probabilistic.score` scores a generations file and writes the scores file to the `path` you give
it, again replacing an existing file only on success. It holds one score per test prefix, in the
order of the generations file. `probabilistic.ScoresReader` reads it back like a generations file,
each score a `suffixeval.Score` with the `prefix_ref` it answers and the `values` of every metric by
name:

```python
with probabilistic.ScoresReader('scores.parquet') as reader:
    scores = reader.read()
print(suffixeval.Summary.of(scores).overall)
print(scores[0].prefix_ref, scores[0].values['joint/kernel_score'])
```

`suffixeval.Summary.of` takes the equal-weight mean of every metric (see
[Scoring](../concepts/scoring.md#the-summary)). On disk the file is a plain Parquet table, one row
per prefix: `case_id`, `prefix_length`, then one column per metric, named as the metric. For any
other breakdown, load it with pandas and group it yourself, for example by prefix length:

```python
import pandas as pd

frame = pd.read_parquet('scores.parquet')
by_prefix_length = frame.groupby('prefix_length')['joint/kernel_score'].mean()
```

## Provenance

Both files record where they come from in their reader's `provenance`, a `suffixeval.Provenance`
with the model's name, `model`, and the task's digest, `task`. A scores file also records
`generations`, the digest of the generations file it was scored from. Check the task digests before
comparing two results (see [Scoring](../concepts/scoring.md#comparable-results)).
