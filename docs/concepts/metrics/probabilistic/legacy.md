# Legacy

The legacy group holds the metrics of earlier work on suffix prediction. They are kept only as
diagnostics, so suffixeval results can be compared with that work, and they **never rank models**.
Each scores the order of the suffix's activities and ignores time. Some of them are proper, but
they compare suffixes more coarsely than [`activity/kernel_score`](activity.md), which is the
proper activity score that ranks.

## Kernel scores with a distance

Each score of this group is the kernel score of the [joint group](joint.md) with the kernel
$k = 1 - d$, for a distance $d$ in $[0, 1]$ between the activities of two suffixes. Its fair
estimate from the samples $x_1, \dots, x_K$ reads as a mean distance to the observed suffix $y$
minus a spread:

$$
\hat S = \frac{1}{K} \sum_{i} d(x_i, y) - \frac{1}{2K(K-1)} \sum_{i \neq j} d(x_i, x_j)
$$

This is the form in which Gneiting and Raftery define the kernel score, with the distance itself
as its kernel ([Strictly proper scoring rules, prediction, and
estimation](https://doi.org/10.1198/016214506000000437), 2007); with a Euclidean distance it is the
energy score. The score is proper when $d$ is negative definite, and strictly proper when, in
addition, no two different distributions of suffixes score the same. Each score is 0 when every
sample holds the observed activities, and lower is better.

Activities are compared through the task's vocabulary, so every activity unseen in train is the
same activity `UNK` (see [Scoring](../../scoring.md#one-score-per-prefix)).

## `legacy/exact_kernel_score`

The kernel score with the exact distance: 0 between two suffixes with the same activities in the
same order, and 1 between any two others. The score is strictly proper, but it sees no partial
similarity: a sample one activity away from the observed suffix scores as badly as one with
nothing in common with it.

## `legacy/bigram_kernel_score`

The kernel score with the bigram distance: the total variation distance, half the L1 distance,
between the frequencies of the consecutive activity pairs of two suffixes. The start and the end
of a suffix count as pairs too, so its first and last activities matter. The score is proper,
but not strictly: two different suffixes can hold the same pairs, such as `a a b a` and
`a b a a`, so a model that confuses them is not penalized for it.

## `legacy/dl_kernel_score`

The kernel score with the normalized Damerau-Levenshtein distance: the fewest insertions,
deletions, substitutions, and swaps of neighbors that turn one suffix into the other, divided by
the length of the longer one. It is the distance suffix prediction is usually evaluated with,
but it is not negative definite, so the score is **improper**: a model can lower its expected
score by forecasting a distribution other than the one it believes.

## Spreads

`legacy/exact_kernel_spread`, `legacy/bigram_kernel_spread`, and
`legacy/dl_kernel_spread` are the spread terms of the three scores:

$$
\frac{1}{2K(K-1)} \sum_{i \neq j} d(x_i, x_j)
$$

Each is 0 when every sample holds the same activities in the same order, and grows as the samples
disagree with each other. Each score equals the mean distance to the observed suffix minus its
spread.

## `legacy/dl_similarity`

The mean normalized Damerau-Levenshtein similarity of the samples to the observed suffix:

$$
1 - \frac{1}{K} \sum_{i} d(x_i, y)
$$

It is the metric suffix prediction has most often reported. It is the only probabilistic metric
where **higher is better**, as in the literature. It is improper: it rewards a model that collapses
its samples onto the single most typical suffix over one that spreads them as the real suffixes
spread.
