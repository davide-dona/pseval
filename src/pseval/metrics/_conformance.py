from collections.abc import Sequence
from typing import NamedTuple

import declarray
import numpy as np

from pseval.metrics import _pairing as pairing_lib


class FullConformance(NamedTuple):
    """Whether one prefix, completed by each of its suffixes, satisfies the Declare model.

    Attributes:
        samples: `[K]` full conformance of the prefix completed by each sample.
        observed: Full conformance of the prefix completed by its observed suffix.
    """

    samples: np.ndarray
    observed: float


def full(
    pairings: Sequence[pairing_lib.Pairing], *, checker: declarray.Checker
) -> list[FullConformance]:
    """Check whether each prefix, completed by each of its samples and by its observed suffix,
    satisfies the Declare model.

    The traces are checked by activity name, all in two batched calls.

    Args:
        pairings: Prefixes, their samples, and their observed suffixes.
        checker: Checks full conformance against the Declare model.

    Returns:
        list[FullConformance]: The full conformance of each pairing, in input order.
    """
    samples = checker.check(
        [
            np.concatenate([pairing.prefix.activities, sample.activities])
            for pairing in pairings
            for sample in pairing.forecast
        ]
    ).full
    observed = checker.check(
        [
            np.concatenate([pairing.prefix.activities, pairing.observed.activities])
            for pairing in pairings
        ]
    ).full
    sample_counts = [len(pairing.forecast) for pairing in pairings]
    return [
        FullConformance(samples=sample_full, observed=float(observed_full))
        for sample_full, observed_full in zip(
            np.split(samples, np.cumsum(sample_counts)[:-1]), observed, strict=True
        )
    ]
