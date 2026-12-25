import dataclasses
from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval.probabilistic import _forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class KernelMatrix:
    """The normalized kernel values of one prefix's samples, among themselves and with the
    observed suffix.

    Attributes:
        between_samples: `[K, K]` float64 kernel between each pair of samples, one on the
            diagonal.
        to_observed: `[K]` float64 kernel between each sample and the observed suffix.
    """

    between_samples: np.ndarray
    to_observed: np.ndarray


class SuffixIndices(NamedTuple):
    """Where one prefix's samples and its observed suffix sit among the distinct suffixes of a
    batch.

    Attributes:
        samples: `[K]` int64 index of each sample's distinct suffix.
        observed: The index of the observed suffix's distinct suffix.
    """

    samples: np.ndarray
    observed: int


@dataclasses.dataclass(frozen=True, eq=False)
class DistinctSuffixes:
    """The distinct suffixes of a batch of prefixes, and where each prefix's suffixes sit among
    them.

    Attributes:
        suffixes: Each distinct suffix once, in order of first appearance.
        indices: Where each prefix's samples and observed suffix sit in `suffixes`, in input
            order.
    """

    suffixes: list[case_lib.Suffix]
    indices: list[SuffixIndices]


def distinct_suffixes(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    key: Callable[[case_lib.Suffix], Hashable],
) -> DistinctSuffixes:
    """Find the distinct suffixes of a batch, so a kernel compares each of them once.

    Suffixes appear prefix by prefix, each prefix's samples in order and then its observed suffix.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        key: The value two suffixes share when the kernel cannot tell them apart.

    Returns:
        DistinctSuffixes: The distinct suffixes and where each prefix's suffixes sit among them.
    """
    positions: dict[Hashable, int] = {}
    suffixes: list[case_lib.Suffix] = []

    def position(suffix: case_lib.Suffix) -> int:
        """The index of a suffix's distinct suffix, recording it on its first occurrence."""
        suffix_key = key(suffix)
        if suffix_key not in positions:
            positions[suffix_key] = len(suffixes)
            suffixes.append(suffix)
        return positions[suffix_key]

    indices = [
        SuffixIndices(
            samples=np.fromiter(
                map(position, scored_prefix.answer), np.int64, len(scored_prefix.answer)
            ),
            observed=position(scored_prefix.observed),
        )
        for scored_prefix in scored_prefixes
    ]
    return DistinctSuffixes(suffixes=suffixes, indices=indices)
