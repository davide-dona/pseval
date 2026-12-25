# Metrics

Each metric compares what a model returned for one prefix with the observed suffix and gives one
value; [Scoring](../scoring.md) explains how those values are averaged into a reported number.
Each metric is named `group/metric`, its group being the part of the suffix it scores, and each
setting has its own metrics. A `Score`, a `Summary`, and a scores file all key their values by
these names, so a logger that groups keys by their prefix before `/`, such as Weights & Biases,
groups the metrics as below.

## Point metrics

A point model is scored with the standard metrics of suffix prediction. The Damerau-Levenshtein
similarity goes back to Tax et al., [Predictive Business Process Monitoring with LSTM Neural
Networks](https://arxiv.org/abs/1612.02130) (2017). Recent work reports it with the mean absolute
errors of the remaining time and of the suffix length, such as [An Uncertainty-Aware ED-LSTM for
Probabilistic Suffix Prediction](https://arxiv.org/abs/2505.21339) (2025).

| Metric | Better | Unit |
| --- | --- | --- |
| [`activity/dl_similarity`](point/activity.md) | higher | none |
| [`suffix_length/absolute_error`](point/suffix-length.md) | lower | events |
| [`remaining_time/absolute_error_days`](point/remaining-time.md) | lower | days |
| [`conformance/conforms`](point/conformance.md) | diagnostic | 0 or 1 |

Each reads one aspect of the suffix, and no single one ranks models on the whole suffix. They
judge a single suffix, not a distribution, so they do not reward a model for knowing how
uncertain the future is: evaluate such a model in the probabilistic setting.

## Probabilistic metrics

The rest of this page covers the probabilistic setting, whose metrics compare a model's `K`
samples with the observed suffix: which ones rank models, how they are estimated, and the full
list.

### Proper scores and diagnostics

A **scoring rule** assigns a number to a forecast distribution $P$ and the outcome $y$ that
was then observed, where a lower number is better. A scoring rule is **proper** when a model gets
the lowest expected score by forecasting the distribution the outcome is really drawn from. A
model therefore cannot improve a proper score by reporting a sharper or a broader distribution
than the one it believes.

Only the scores marked as ranking in [Every metric](#every-metric) rank models, and each of them is
proper. Every other metric is a diagnostic: it explains why a ranking score is what it is, such as a
forecast that is too narrow, but a model can improve it without forecasting better, or it compares
suffixes more coarsely than a ranking score does. A diagnostic never ranks. The [legacy
group](probabilistic/legacy.md) holds the metrics of earlier work on suffix prediction, kept only as
diagnostics so results can be compared with it, and none of them ranks, not even the proper ones.

### Fair estimates from samples

A model returns `K` samples, not a distribution. Scoring the empirical distribution of the samples
as if it were the model's distribution favors a model whose samples are less spread than its
distribution, and the more so the smaller `K` is. Each proper score in suffixeval is computed in its
**fair** form, which averages over pairs of distinct samples $i \neq j$ only. The fair form is an
unbiased estimate of the score of the distribution the samples are drawn from, for any $K \geq 2$
(Ferro, [Fair scores for ensemble
forecasts](https://ore.exeter.ac.uk/repository/handle/10871/20641), 2014). Hence
`probabilistic.validate`, which draws 32 samples by default, and `probabilistic.generate`, which
draws 100, estimate the same quantity.

Every proper score splits into a term measuring how far the samples lie from the observed suffix,
minus a **spread** term measuring how far they lie from each other. suffixeval reports the spread as
a diagnostic beside each score, so a score can be read as accuracy minus spread.

#### Point forecasts

This is the probabilistic setting with a single sample, not the point setting. With $K = 1$ there is
no pair of distinct samples, so the fair form is undefined. suffixeval then scores the single sample
$x$ as a **point forecast**, a distribution certain of $x$: every spread is 0, a kernel score is $1
- k(x, y)$, and a CRPS is $|x - y|$. This is the exact score of a deterministic model. For a model
that samples at random, it scores one draw as if the model were certain of it, which on average
scores worse than the fair estimate of the same model at $K \geq 2$. A result at $K = 1$ therefore
compares only with other results at $K = 1$.

### Every metric

| Metric | Ranks | Proper | Unit |
| --- | --- | --- | --- |
| [`joint/kernel_score`](probabilistic/joint.md) | yes | yes | none |
| [`activity/kernel_score`](probabilistic/activity.md) | yes | yes | none |
| [`activity/kernel_spread`](probabilistic/activity.md) | no | no | none |
| [`suffix_length/crps`](probabilistic/suffix-length.md) | yes | yes | events |
| [`suffix_length/crps_spread`](probabilistic/suffix-length.md) | no | no | events |
| [`suffix_length/pit`](probabilistic/suffix-length.md) | no | no | quantile in $[0, 1]$ |
| [`remaining_time/crps_days`](probabilistic/remaining-time.md) | yes | yes | days |
| [`remaining_time/crps_spread_days`](probabilistic/remaining-time.md) | no | no | days |
| [`remaining_time/pit`](probabilistic/remaining-time.md) | no | no | quantile in $[0, 1]$ |
| [`conformance/sample_rate`](probabilistic/conformance.md) | no | no | fraction of samples |
| [`legacy/exact_kernel_score`](probabilistic/legacy.md) | no | strictly | none |
| [`legacy/exact_kernel_spread`](probabilistic/legacy.md) | no | no | none |
| [`legacy/bigram_kernel_score`](probabilistic/legacy.md) | no | yes | none |
| [`legacy/bigram_kernel_spread`](probabilistic/legacy.md) | no | no | none |
| [`legacy/dl_kernel_score`](probabilistic/legacy.md) | no | no | none |
| [`legacy/dl_kernel_spread`](probabilistic/legacy.md) | no | no | none |
| [`legacy/dl_similarity`](probabilistic/legacy.md) | no | no | none, higher is better |

`joint/kernel_score` is the headline metric: it is the only ranking score that compares the
activities and the times of a suffix together. Lower is better for every metric but
`legacy/dl_similarity`, which keeps the orientation of the literature.
