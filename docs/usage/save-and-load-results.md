# Save and load results

An evaluation on test leaves two files, both Parquet: the generations file, which holds the
model's samples, and the scores file, which holds their metrics. You choose where each is
written, and pseval reads both back.

## The generations file

`pseval.generate` writes one forecast per scored test prefix to the `path` you give it, and
returns that path. A forecast holds the prefix it answers, its `PrefixRef`, and its samples. An
existing file is replaced only once generation succeeds, so a failed run leaves it as it was.

`pseval.GenerationsReader` reads the file back. The file is stored in blocks, one per batch the
model answered, and `read_block` decodes one at a time, so a large file never sits in memory
whole:

```python
with pseval.GenerationsReader('generations.parquet') as reader:
    print(reader.provenance.model, reader.num_prefixes)
    for index in range(reader.num_blocks):
        for forecast in reader.read_block(index):
            print(forecast.prefix_ref, forecast.lengths)
```

`reader.read()` decodes every block at once instead. Each forecast iterates over its samples, each
a `pseval.PredictedSuffix` with `activities` and `inter_event_minutes` (see
[Models](../concepts/models.md#building-a-forecast)).

## The scores file

`pseval.score` scores a generations file and writes the scores file to the `path` you give it,
again replacing an existing file only on success. It holds one score per test prefix, in the
order of the generations file and in the same blocks. `pseval.ScoresReader` reads it back like a
generations file, each score a `pseval.Score` with the `prefix_ref` it answers and the `values`
of every metric by name:

```python
with pseval.ScoresReader('scores.parquet') as reader:
    scores = reader.read()
print(pseval.Summary.of(scores).overall)
print(scores[0].prefix_ref, scores[0].values['signature_kernel_score'])
```

`pseval.Summary.of` takes the equal-weight mean of every metric (see
[Scoring](../concepts/scoring.md#the-summary)). On disk the file is a plain Parquet table, one row
per prefix: `case_id`, `prefix_length`, then one column per metric. For any other breakdown, load
it with pandas and group it yourself, for example by prefix length:

```python
import pandas as pd

frame = pd.read_parquet('scores.parquet')
by_prefix_length = frame.groupby('prefix_length')['signature_kernel_score'].mean()
```

## Provenance

Both files record where they come from in their reader's `provenance`, a `pseval.Provenance`
with the model's name, `model`, and the task's digest, `task`. A scores file also records
`generations`, the digest of the generations file it was scored from. Check the task digests before comparing two results (see
[Scoring](../concepts/scoring.md#comparable-results)).
