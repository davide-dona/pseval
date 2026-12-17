from collections.abc import Sequence
from typing import Protocol

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein

from pseval._log import case as case_lib
from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._metrics.signature import kernel as kernel_lib
from pseval._task.fitted import vocabulary as vocabulary_lib

# The activities of one suffix, each as its vocabulary code.
Codes = tuple[int, ...]


class Distance(Protocol):
    """A distance in [0, 1] between suffixes, zero between equal ones."""

    def __call__(self, *, left: Sequence[Codes], right: Sequence[Codes]) -> np.ndarray:
        """Return the distance between every suffix of `left` and every suffix of `right`.

        Args:
            left: `N` suffixes.
            right: `M` suffixes.

        Returns:
            np.ndarray: `[N, M]` float64, row `i` and column `j` holding the distance from
            `left[i]` to `right[j]`.
        """
        ...


def exact(*, left: Sequence[Codes], right: Sequence[Codes]) -> np.ndarray:
    """Return 0 between equal suffixes and 1 between any two different ones.

    Args:
        left: `N` suffixes.
        right: `M` suffixes.

    Returns:
        np.ndarray: `[N, M]` float64 distance from each `left` suffix to each `right` suffix.
    """
    ids: dict[Codes, int] = {}
    left_ids = [ids.setdefault(suffix, len(ids)) for suffix in left]
    right_ids = [ids.setdefault(suffix, len(ids)) for suffix in right]
    return np.not_equal.outer(left_ids, right_ids).astype(np.float64)


def bigram(*, left: Sequence[Codes], right: Sequence[Codes], alphabet: int) -> np.ndarray:
    """Return the total variation distance, half the L1 distance, between the frequencies of the
    consecutive activity pairs of two suffixes.

    The start and the end of a suffix count as pairs too, so its first and last activities
    matter, and two empty suffixes are at distance 0.

    Args:
        left: `N` suffixes.
        right: `M` suffixes.
        alphabet: How many codes an activity can have, every code lying below it.

    Returns:
        np.ndarray: `[N, M]` float64 distance from each `left` suffix to each `right` suffix.
    """
    left_ids = [_bigram_ids(suffix, alphabet=alphabet) for suffix in left]
    right_ids = [_bigram_ids(suffix, alphabet=alphabet) for suffix in right]
    # The pairs either side holds, one frequency column each.
    columns = np.unique(np.concatenate([*left_ids, *right_ids]))
    left_shares = _bigram_shares(left_ids, columns=columns)
    right_shares = _bigram_shares(right_ids, columns=columns)
    return 0.5 * np.abs(left_shares[:, None, :] - right_shares[None, :, :]).sum(axis=-1)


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


def kernels(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    distance: Distance,
) -> list[kernel_lib.Kernels]:
    """Return the kernel `1 - d` of each prefix's samples, among themselves and with the observed
    suffix, for a distance `d` between their activities.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary. Every activity outside it, observed or sampled, is the
            one activity `UNK`.
        distance: The distance between two suffixes.

    Returns:
        list[kernel_lib.Kernels]: The kernels of each prefix, in input order.
    """
    return [
        _prefix_kernels(scored_prefix, vocabulary=vocabulary, distance=distance)
        for scored_prefix in scored_prefixes
    ]


def _prefix_kernels(
    scored_prefix: scored_prefix_lib.ScoredPrefix,
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    distance: Distance,
) -> kernel_lib.Kernels:
    """Return the kernels of one prefix, the distance computed once per distinct sample.

    Args:
        scored_prefix: The scored prefix whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, which codes the activities.
        distance: The distance between two suffixes.

    Returns:
        kernel_lib.Kernels: The kernels of the prefix.
    """
    positions: dict[Codes, int] = {}
    samples = np.fromiter(
        (
            positions.setdefault(_codes(sample, vocabulary=vocabulary), len(positions))
            for sample in scored_prefix.forecast
        ),
        np.int64,
        len(scored_prefix.forecast),
    )
    distinct = list(positions)
    between_samples = distance(left=distinct, right=distinct)[samples[:, None], samples[None, :]]
    observed = [_codes(scored_prefix.observed, vocabulary=vocabulary)]
    to_observed = distance(left=distinct, right=observed)[samples, 0]
    return kernel_lib.Kernels(between_samples=1.0 - between_samples, to_observed=1.0 - to_observed)


def _codes(suffix: case_lib.Suffix, *, vocabulary: vocabulary_lib.Vocabulary) -> Codes:
    """Code the activities of a suffix, since a code compares faster than a name.

    Args:
        suffix: The suffix, sampled or observed.
        vocabulary: The task's vocabulary, which codes every activity outside it as `UNK`.

    Returns:
        Codes: The vocabulary code of each activity, in order.
    """
    return tuple(vocabulary.encode(suffix.activities).tolist())


def _bigram_ids(suffix: Codes, *, alphabet: int) -> np.ndarray:
    """Give an id to each consecutive pair of a suffix bounded by its start and its end.

    The bound has the code `alphabet`, which no activity has, and the pair `(a, b)` the id
    `a * (alphabet + 1) + b`.

    Args:
        suffix: The suffix, `L` activity codes.
        alphabet: How many codes an activity can have, every code lying below it.

    Returns:
        np.ndarray: `[L + 1]` int64 id of each pair, in order.
    """
    sequence = np.array([alphabet, *suffix, alphabet], dtype=np.int64)
    return sequence[:-1] * (alphabet + 1) + sequence[1:]


def _bigram_shares(ids: Sequence[np.ndarray], *, columns: np.ndarray) -> np.ndarray:
    """Count the pairs of each suffix into frequencies, one column per pair.

    Args:
        ids: The pair ids of each of `N` suffixes, at least one each, each among `columns`.
        columns: `[C]` the sorted pair ids, one per column.

    Returns:
        np.ndarray: `[N, C]` float64 share of each suffix's pairs that each column holds.
    """
    counts = np.zeros((len(ids), len(columns)))
    owners = np.repeat(np.arange(len(ids)), [len(suffix_ids) for suffix_ids in ids])
    np.add.at(counts, (owners, np.searchsorted(columns, np.concatenate(ids))), 1.0)
    return counts / counts.sum(axis=1, keepdims=True)
