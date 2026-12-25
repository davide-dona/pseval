# Check calibration

A summary tells you how good a probabilistic model's forecasts are on average, not whether their
spread is right. The PIT metrics, `suffix_length/pit` and `remaining_time/pit`, place each observed
value among the model's samples for its prefix, as a quantile in $[0, 1]$ (see [Suffix
length](../concepts/metrics/probabilistic/suffix-length.md)). Over the prefixes of a calibrated
model they are uniform, and their histogram shows how a model departs from that.

The scores file holds one PIT per test prefix, so read it with pandas and plot each column:

```python
import matplotlib.pyplot as plt
import pandas as pd

frame = pd.read_parquet('scores.parquet')
figure, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for axis, name in zip(axes, ['suffix_length/pit', 'remaining_time/pit']):
    axis.hist(frame[name], bins=10, range=(0, 1), density=True)
    axis.axhline(1, color='black', linewidth=1)
    axis.set_title(name)
plt.show()
```

The black line is the uniform density a calibrated model reaches. Read the shape against it:

| Shape | The model's samples are |
| --- | --- |
| Flat | Calibrated. |
| U, piled at both ends | Too narrow: the observed value often falls outside them. |
| Hump in the middle | Too wide: they spread beyond where the observed values fall. |
| Piled near 0 | Too long: the case ends earlier than they forecast. |
| Piled near 1 | Too short: the case runs longer than they forecast. |

The summary's mean PIT detects only the last two, since a U and a hump both average near 0.5.
`probabilistic.validate` returns a summary alone, so the histogram is drawn from a scores file,
which covers the test split.
