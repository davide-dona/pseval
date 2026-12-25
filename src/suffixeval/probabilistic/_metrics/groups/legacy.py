from collections.abc import Sequence

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.kernels import matrix as matrix_lib
from suffixeval.probabilistic._metrics.kernels import suffix as suffix_kernel
from suffixeval.probabilistic._metrics.scoring_rules import kernel as kernel_rules

# The metrics of the legacy group, in column order.
NAMES = (
    'legacy/exact_kernel_score',
    'legacy/exact_kernel_spread',
    'legacy/bigram_kernel_score',
    'legacy/bigram_kernel_spread',
    'legacy/dl_kernel_score',
    'legacy/dl_kernel_spread',
    'legacy/dl_similarity',
)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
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
    return [
        dict(
            zip(
                NAMES,
                (
                    *_score_and_spread(exact),
                    *_score_and_spread(bigram),
                    *_score_and_spread(damerau_levenshtein),
                    # The mean of `1 - d` to the observed suffix.
                    float(damerau_levenshtein.to_observed.mean()),
                ),
                strict=True,
            )
        )
        for exact, bigram, damerau_levenshtein in zip(
            suffix_kernel.exact_kernel_matrices(
                scored_prefixes=scored_prefixes, vocabulary=vocabulary
            ),
            suffix_kernel.bigram_kernel_matrices(
                scored_prefixes=scored_prefixes, vocabulary=vocabulary
            ),
            suffix_kernel.damerau_levenshtein_kernel_matrices(
                scored_prefixes=scored_prefixes, vocabulary=vocabulary
            ),
            strict=True,
        )
    ]


def _score_and_spread(matrix: matrix_lib.KernelMatrix) -> tuple[float, float]:
    """Return the fair kernel score of one prefix's kernel matrix and its spread term.

    Args:
        matrix: The normalized kernel matrix of at least one sample.

    Returns:
        tuple[float, float]: The score and its spread, in that order.
    """
    return kernel_rules.kernel_score(matrix), kernel_rules.kernel_spread(matrix)
