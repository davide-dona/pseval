# Compare with baselines

A score means little on its own: report it beside the baselines of `suffixeval.baselines`, which
tell how much a model learns from the prefix. [Models](../concepts/models.md#baselines) explains
what each baseline samples and what beating it shows.

A baseline is an ordinary model, so you generate and score it exactly like yours. Both baselines
read the task's train split when built, and take a `seed` for the generator they sample with:

```python
import suffixeval
from suffixeval import baselines, probabilistic

task = suffixeval.Task.from_hub('sepsis')
baseline_models = {
    'unconditional': baselines.Unconditional(task, seed=0),
    'backoff_matching': baselines.BackoffMatching(task, min_matches=10, seed=0),
}
for name, baseline in baseline_models.items():
    generations = probabilistic.generate(
        model=baseline, task=task, path=f'{name}_generations.parquet', model_name=name
    )
    probabilistic.score(generations, task, path=f'{name}_scores.parquet')
```

`min_matches` is the fewest train prefixes `BackoffMatching` requires to match the prefix's
recent activities before it uses them, at least 1.

Compare each baseline's summary with your model's. Each scores file records the model's name and
the digest of the task it was scored on, so you can check that all of them come from the same task
(see [Scoring](../concepts/scoring.md#comparable-results)):

```python
for path in ['scores.parquet', 'unconditional_scores.parquet', 'backoff_matching_scores.parquet']:
    with probabilistic.ScoresReader(path) as reader:
        print(
            reader.provenance.model,
            reader.provenance.task[:12],
            suffixeval.Summary.of(reader.read()).overall['joint/kernel_score'],
        )
```
