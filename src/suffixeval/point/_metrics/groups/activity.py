from collections.abc import Sequence

from suffixeval._metrics import edit_distance
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.point import _prediction as prediction_lib

# The metrics of the activity group, in column order.
NAMES = ('activity/dl_similarity',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[prediction_lib.Prediction]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
) -> list[dict[str, float]]:
    """Return the normalized Damerau-Levenshtein similarity between the activities of each
    predicted suffix and of the observed one.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        vocabulary: The task's vocabulary, which codes the activities.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    rows = []
    for scored_prefix in scored_prefixes:
        distance = edit_distance.damerau_levenshtein(
            left=[
                edit_distance.activity_codes(
                    suffix=scored_prefix.answer.suffix, vocabulary=vocabulary
                )
            ],
            right=[
                edit_distance.activity_codes(suffix=scored_prefix.observed, vocabulary=vocabulary)
            ],
        )
        rows.append(dict(zip(NAMES, (1.0 - float(distance[0, 0]),), strict=True)))
    return rows
