# Joint

The joint family scores the whole suffix, its activities and their times together. It holds one
metric, `signature_kernel_score`, the headline metric of pseval.

## `signature_kernel_score`

Given a normalized kernel $k$ on suffixes, the kernel score of a forecast distribution $P$ at
an observed suffix $y$ is defined as:

$$
S(P, y) = \tfrac{1}{2} \, \mathbb{E}\, k(X, X') - \mathbb{E}\, k(X, y) + \tfrac{1}{2},
\qquad X, X' \overset{\mathrm{i.i.d.}}{\sim} P
$$

pseval uses the [signature kernel](signature-kernel.md) of the joint path, and estimates the score
from the samples $x_1, \dots, x_K$ in its fair form:

$$
\hat S = \frac{1}{2K(K-1)} \sum_{i \neq j} k(x_i, x_j) - \frac{1}{K} \sum_{i} k(x_i, y)
+ \frac{1}{2}
$$

The score is 0 when every sample equals the observed suffix, and lower is better. It is proper:
the model minimizes its expected value by sampling from the distribution of suffixes it believes.

A sample scores well only if it gets the order of the activities and the waits between them
right at once, so this score can rank two models whose activity and time scores disagree.
