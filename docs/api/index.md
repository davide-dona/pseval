# API reference

suffixeval has four entry points, and every public name is importable from one of them. Nothing
deeper is public.

| Entry point | Holds |
| --- | --- |
| [`suffixeval`](suffixeval.md) | What both settings share: tasks and recipes, logs and prefixes, scores and summaries. |
| [`suffixeval.point`](point.md) | Evaluating a model that predicts one suffix per prefix. |
| [`suffixeval.probabilistic`](probabilistic.md) | Evaluating a model that samples suffixes. |
| [`suffixeval.baselines`](baselines.md) | The probabilistic baseline models `Unconditional` and `BackoffMatching`. |
