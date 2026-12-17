import functools
from collections.abc import Sequence

from pseval._metrics import distances, scoring_rules
from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._metrics.signature import kernel as kernel_lib
from pseval._task.fitted import vocabulary as vocabulary_lib

# The metrics of the distance group, in column order.
NAMES = (
    'distance/exact_kernel_score',
    'distance/exact_kernel_spread',
    'distance/bigram_kernel_score',
    'distance/bigram_kernel_spread',
    'distance/dl_kernel_score',
    'distance/dl_kernel_spread',
    'distance/dl_similarity',
)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
) -> list[dict[str, float]]:
    """Return the fair kernel score of each prefix's samples over their activities, with the
    kernel `1 - d` of the exact, the bigram, and the Damerau-Levenshtein distance `d`, each with
    its spread term, and the mean Damerau-Levenshtein similarity of the samples to the observed
    suffix.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        vocabulary: The task's vocabulary, which codes the activities.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    exact, bigram, damerau_levenshtein = (
        distances.kernels(scored_prefixes, vocabulary=vocabulary, distance=distance)
        for distance in (
            distances.exact,
            functools.partial(distances.bigram, alphabet=len(vocabulary.names)),
            distances.damerau_levenshtein,
        )
    )
    return [
        dict(
            zip(
                NAMES,
                (
                    *_score_and_spread(exact_kernels),
                    *_score_and_spread(bigram_kernels),
                    *_score_and_spread(dl_kernels),
                    # The mean of `1 - d` to the observed suffix.
                    float(dl_kernels.to_observed.mean()),
                ),
                strict=True,
            )
        )
        for exact_kernels, bigram_kernels, dl_kernels in zip(
            exact, bigram, damerau_levenshtein, strict=True
        )
    ]


def _score_and_spread(kernels: kernel_lib.Kernels) -> tuple[float, float]:
    """Return the fair kernel score of one prefix's kernels and its spread term.

    Args:
        kernels: The normalized kernels of at least two samples.

    Returns:
        tuple[float, float]: The score and its spread, in that order.
    """
    return scoring_rules.kernel_score(kernels), scoring_rules.kernel_spread(kernels)
