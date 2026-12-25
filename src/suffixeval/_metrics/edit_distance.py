from collections.abc import Sequence

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein

from suffixeval._log import case as case_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib

# The activities of one suffix, each as its vocabulary code.
Codes = tuple[int, ...]


def activity_codes(suffix: case_lib.Suffix, vocabulary: vocabulary_lib.Vocabulary) -> Codes:
    """Code the activities of a suffix, since a code compares faster than a name.

    Args:
        suffix: The suffix, predicted or observed.
        vocabulary: The task's vocabulary, which codes every activity outside it as `UNK`.

    Returns:
        Codes: The vocabulary code of each activity, in order.
    """
    return tuple(vocabulary.encode(suffix.activities).tolist())


def damerau_levenshtein(*, left: Sequence[Codes], right: Sequence[Codes]) -> np.ndarray:
    """Return the fewest insertions, deletions, substitutions and swaps of neighbors that turn
    one suffix into the other, divided by the length of the longer one.

    It is 0 between equal suffixes, 1 between suffixes with nothing in common, and 0 between two
    empty suffixes.

    Args:
        left: `N` suffixes.
        right: `M` suffixes.

    Returns:
        np.ndarray: `[N, M]` float64 distance from each `left` suffix to each `right` suffix.
    """
    return process.cdist(
        queries=left,
        choices=right,
        scorer=DamerauLevenshtein.normalized_distance,
        dtype=np.float64,
    )
