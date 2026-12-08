# Suffix length

The suffix length family scores how many events are left in the case. The length of a suffix is
its number of events, and the observed length is that of the observed suffix.

## `suffix_length_crps`

The Continuous Ranked Probability Score (CRPS) compares a distribution over numbers with the
number observed. For a distribution $P$ and an observation $y$ it is defined as:

$$
\mathrm{CRPS}(P, y) = \mathbb{E}\,|X - y| - \tfrac{1}{2}\,\mathbb{E}\,|X - X'|,
\qquad X, X' \overset{\mathrm{i.i.d.}}{\sim} P
$$

pseval estimates it from the sample lengths $x_1, \dots, x_K$ in its fair form:

$$
\widehat{\mathrm{CRPS}} = \frac{1}{K} \sum_i |x_i - y|
- \frac{1}{2K(K-1)} \sum_{i \neq j} |x_i - x_j|
$$

It is measured in events, it is 0 when every sample has the observed length, and lower is better.
The CRPS of a forecast that puts all its probability on one length is the absolute error, so
the score reads as an error in events that credits a model for spreading its samples where the
length is uncertain.

## `suffix_length_crps_spread`

The second term of the CRPS, half the mean distance between two distinct sample lengths, in
events. It measures how spread the model's lengths are, regardless of the observed length.

## `suffix_length_truth_quantile`

Where the observed length falls among the sample lengths, as a quantile in $[0, 1]$. It is the
randomized Probability Integral Transform (PIT):

$$
\frac{\#\{x_i < y\} + V \bigl(\#\{x_i = y\} + 1\bigr)}{K + 1}
$$

where the uniform $V$ spreads the observation over its ties, since lengths are integers and ties
are common. If the model's samples come from the distribution of the observed lengths, the
quantile is uniform on $[0, 1]$ over the prefixes. Quantiles piled near 0 mean the model
forecasts suffixes longer than observed; near 1, shorter. Its histogram over the scores file
shows this better than its mean, which is 0.5 for a calibrated model. $V$ is seeded by the
prefix, so scoring the same file twice gives the same values.

## `truncated_sample_rate`

The fraction of the prefix's samples that the model closed at the length cap,
`task.max_suffix_length`, without ending them (see [Models](../models.md#building-a-forecast)).
A truncated sample is scored with the length it reached, so a high rate means the suffix length
scores understate how long the model's suffixes would have run.
