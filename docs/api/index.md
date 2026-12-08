# API reference

pseval has three entry points, and every public name is importable from one of them. Nothing
deeper is public.

| Entry point | Holds |
| --- | --- |
| [`pseval`](pseval.md) | Tasks and recipes, logs and prefixes, the model interface, evaluation, and the results files. |
| [`pseval.baselines`](baselines.md) | The baseline models `Unconditional` and `BackoffMatching`. |
| [`pseval.metrics`](metrics.md) | The metric families and `metric_names`. |
