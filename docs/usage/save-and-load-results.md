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
again replacing an existing file only on success. `pseval.Scores.read` reads it back:

```python
scores = pseval.Scores.read('scores.parquet')
print(scores.summary().overall)
```

`scores.frame` is a DataFrame with one row per test prefix, in the order of the generations file:
`case_id`, `prefix_length`, `suffix_length`, then one column per metric. `scores.summary()` takes
the equal-weight mean of every metric column (see [Scoring](../concepts/scoring.md#the-summary)).
For any other breakdown, group the frame yourself, for example by prefix length:

```python
by_prefix_length = scores.frame.groupby('prefix_length')['signature_kernel_score'].mean()
```

## Provenance

Both files record where they come from: `reader.provenance` for a generations file and
`scores.provenance` for a scores file, each a `pseval.Provenance` with the model's name, `model`,
and the task's digest, `task`. A scores file also records `generations`, the digest of the
generations file it was scored from. Check the task digests before comparing two results (see
[Scoring](../concepts/scoring.md#comparable-results)).
