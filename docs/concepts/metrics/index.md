# Metrics

Each metric compares a model's `K` samples for one prefix with the observed suffix and gives one
value; [Scoring](../scoring.md) explains how those values are averaged into a reported number.
This page explains which metrics rank models and lists them all, and each group has its own page.

## Proper scores and diagnostics

A **scoring rule** assigns a number to a forecast distribution $P$ and the outcome $y$ that
was then observed, where a lower number is better. A scoring rule is **proper** when a model gets
the lowest expected score by forecasting the distribution the outcome is really drawn from. A
model therefore cannot improve a proper score by reporting a sharper or a broader distribution
than the one it believes.

Only proper scores rank models, those marked proper in [Every metric](#every-metric). Every other metric is a
diagnostic: it explains why a proper score is what it is, such as a forecast that is too narrow,
but a model can improve it without forecasting better. A diagnostic never ranks.

## Fair estimates from samples

A model returns `K` samples, not a distribution. Scoring the empirical distribution of the
samples as if it were the model's distribution favors a model whose samples are less spread than
its distribution, and the more so the smaller `K` is. Each proper score in pseval is computed in
its **fair** form, which averages over pairs of distinct samples $i \neq j$ only. The fair form
is an unbiased estimate of the score of the distribution the samples are drawn from, for any
$K \geq 2$ (Ferro, [Fair scores for ensemble
forecasts](https://ore.exeter.ac.uk/repository/handle/10871/20641), 2014).
Hence `pseval.validate`, which draws 32 samples by default, and `pseval.generate`, which draws 100,
estimate the same quantity.

Every proper score splits into a term measuring how far the samples lie from the observed suffix,
minus a **spread** term measuring how far they lie from each other. pseval reports the spread as a
diagnostic beside each score, so a score can be read as accuracy minus spread.

## Every metric

Each metric is named `group/metric`, its group being the part of the suffix it scores. Every
group has its own page. A `Score`, a `Summary`, and a scores file all key their values by these
names, so a logger that groups keys by their prefix before `/`, such as Weights & Biases, groups
the metrics as below.

| Metric | Proper | Unit |
| --- | --- | --- |
| [`joint/kernel_score`](joint.md) | yes | none |
| [`activity/kernel_score`](activity.md) | yes | none |
| [`activity/kernel_spread`](activity.md) | no | none |
| [`suffix_length/crps`](suffix-length.md) | yes | events |
| [`suffix_length/crps_spread`](suffix-length.md) | no | events |
| [`suffix_length/pit`](suffix-length.md) | no | quantile in $[0, 1]$ |
| [`remaining_time/crps_days`](remaining-time.md) | yes | days |
| [`remaining_time/crps_spread_days`](remaining-time.md) | no | days |
| [`remaining_time/pit`](remaining-time.md) | no | quantile in $[0, 1]$ |
| [`conformance/sample_rate`](conformance.md) | no | fraction of samples |

`joint/kernel_score` is the headline metric: it is the only proper score that compares the
activities and the times of a suffix together.
