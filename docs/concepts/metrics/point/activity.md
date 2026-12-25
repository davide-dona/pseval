# Activity

The activity group compares the order of the predicted activities with the observed one and
ignores time.

## `activity/dl_similarity`

The normalized Damerau-Levenshtein similarity between the predicted suffix $\hat y$ and the
observed suffix $y$:

$$
1 - \frac{\mathrm{DL}(\hat y, y)}{\max(|\hat y|, |y|)}
$$

$\mathrm{DL}$ counts the fewest insertions, deletions, substitutions, and swaps of neighbors that
turn one activity sequence into the other. The similarity is 1 when the two sequences are equal
and 0 when they have nothing in common, so **higher is better**.

Activities are compared through the task's vocabulary, so every activity unseen in train is the
same activity `UNK` (see [Scoring](../../scoring.md#one-score-per-prefix)).

The probabilistic setting reports the mean of the same similarity over a model's samples, as
[`legacy/dl_similarity`](../probabilistic/legacy.md).
