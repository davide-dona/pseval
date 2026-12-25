from collections.abc import Sequence
from typing import Protocol

import numpy as np

from suffixeval._metrics import edit_distance
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.kernels import matrix as matrix_lib


class Distance(Protocol):
    """A distance in [0, 1] between suffixes, zero between equal ones."""

    def __call__(
        self, *, left: Sequence[edit_distance.Codes], right: Sequence[edit_distance.Codes]
    ) -> np.ndarray:
        """Return the distance between every suffix of `left` and every suffix of `right`.

        Args:
            left: `N` suffixes.
            right: `M` suffixes.

        Returns:
            np.ndarray: `[N, M]` float64, row `i` and column `j` holding the distance from
            `left[i]` to `right[j]`.
        """
        ...


def exact(
    *, left: Sequence[edit_distance.Codes], right: Sequence[edit_distance.Codes]
) -> np.ndarray:
    """Return 0 between equal suffixes and 1 between any two different ones.

    Args:
        left: `N` suffixes.
        right: `M` suffixes.

    Returns:
        np.ndarray: `[N, M]` float64 distance from each `left` suffix to each `right` suffix.
    """
    ids: dict[edit_distance.Codes, int] = {}
    left_ids = [ids.setdefault(suffix, len(ids)) for suffix in left]
    right_ids = [ids.setdefault(suffix, len(ids)) for suffix in right]
    return np.not_equal.outer(left_ids, right_ids).astype(np.float64)


def bigram(
    *, left: Sequence[edit_distance.Codes], right: Sequence[edit_distance.Codes], alphabet: int
) -> np.ndarray:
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


def kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    distance: Distance,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's kernel matrix `1 - d`, each distinct suffix of the batch coded once
    and each distinct sample of a prefix compared once.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, which codes the activities.
        distance: The distance between two suffixes.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    distinct = matrix_lib.distinct_suffixes(
        scored_prefixes=scored_prefixes, key=lambda suffix: tuple(suffix.activities)
    )
    codes = [
        edit_distance.activity_codes(suffix=suffix, vocabulary=vocabulary)
        for suffix in distinct.suffixes
    ]
    result = []
    for indices in distinct.indices:
        # `samples[i]` is the distinct sample of sample `i`.
        unique, samples = np.unique(indices.samples, return_inverse=True)
        sample_codes = [codes[index] for index in unique]
        between_samples = distance(left=sample_codes, right=sample_codes)
        to_observed = distance(left=sample_codes, right=[codes[indices.observed]])
        result.append(
            matrix_lib.KernelMatrix(
                between_samples=1.0 - between_samples[samples[:, None], samples[None, :]],
                to_observed=1.0 - to_observed[samples, 0],
            )
        )
    return result


def _bigram_ids(suffix: edit_distance.Codes, *, alphabet: int) -> np.ndarray:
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
