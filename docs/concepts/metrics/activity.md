# Activity

The activity group scores the order of the suffix's activities and ignores time.

## `activity/kernel_score`

The kernel score of the [joint group](joint.md), computed with the
[signature kernel](signature-kernel.md) of the activity paths, which drop every wait. Two
suffixes with the same activities in the same order are equal under this kernel, whatever their
times. The score is proper, 0 when every sample holds the observed activities, and lower is
better.

## `activity/kernel_spread`

The spread term of the activity kernel score:

$$
\frac{1}{2} \Bigl(1 - \frac{1}{K(K-1)} \sum_{i \neq j} k(x_i, x_j)\Bigr)
$$

It is 0 when every sample holds the same activities in the same order, and grows as the samples
disagree with each other. The score equals one minus the mean similarity to the observed suffix,
minus this spread. A model whose spread is near 0 while its score is high forecasts one
continuation with confidence, and it is the wrong one.
