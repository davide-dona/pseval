# pseval

Evaluation protocol for probabilistic suffix prediction in predictive process monitoring.

```bash
uv add git+https://github.com/davide-dona/pseval@v1.0.0
```

Train your model on `benchmark.train` and `benchmark.validation` however you like, comparing
candidates with `pseval.validate`. pseval only calls its `sample`, which must return one
`pseval.Forecast` per prefix, each sample at most `benchmark.max_suffix_length` events long, then
scores the test samples. Activities unseen in train are scored as one unknown activity. Build a
forecast with `pseval.Forecast.from_suffixes` from separate `pseval.Suffix` samples, or with
`pseval.Forecast.from_padded` from `[K, L]` padded activity names and inter-event minutes.

```python
import pseval

benchmark = pseval.load_benchmark('sepsis')
model = train(benchmark.train, benchmark.validation)  # yours
print(pseval.validate(model, benchmark).overall['signature_kernel_score'])

generations = pseval.generate(
    model=model,
    benchmark=benchmark,
    path=directory / 'generations.parquet',
    model_name='mine',
)
scores = pseval.Scores.read(pseval.score(generations=generations, benchmark=benchmark))
print(scores.summary().overall)
print(pseval.skill(scores, benchmark).overall)
```
