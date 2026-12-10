# `pseval.metrics`

Names of the metrics pseval computes: the keys of `Score.values` and `Summary.overall`, and the
metric columns of a scores file.
[Metrics](../concepts/metrics/index.md) explains what each one measures.

## `Family`

A string enum grouping the metrics by what part of the suffix they score. Each member's value is
its name in lower case, such as `'suffix_length'`.

| Member | Scores |
| --- | --- |
| `JOINT` | The activities and times of the suffix together. |
| `ACTIVITY` | The order of the suffix's activities, ignoring time. |
| `SUFFIX_LENGTH` | The number of events left in the case. |
| `REMAINING_TIME` | The time left until the case's last event. |
| `CONFORMANCE` | Whether the completed case satisfies the Declare model mined on train. |

## `metric_names`

```python
metric_names(
    *, families: Collection[Family] | None = None, proper: bool | None = None
) -> list[str]
```

Names the metrics that pass every given filter, in the column order of a scores file.
`families` keeps only the metrics of those families, and `None` keeps every family. `proper=True`
keeps only the proper scores, `proper=False` only the diagnostics, and `None` keeps both. See
[Select on validation](../usage/select-on-validation.md#group-metrics-by-family).
