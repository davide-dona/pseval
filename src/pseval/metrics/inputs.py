import dataclasses
import zlib
from collections.abc import Mapping, Sequence
from typing import Self

import declarray
import numpy as np

from pseval import data
from pseval.metrics import signature

# Seeds the uniform that breaks PIT ties, together with the prefix.
PIT_SEED = 42


@dataclasses.dataclass(frozen=True, eq=False)
class Pairing:
    """One prefix's forecast and the observed suffix it is scored against.

    Attributes:
        prefix_activities: The activity names of the prefix, those outside the vocabulary as
            `UNK`.
        forecast: The prefix and the model's samples for it, their activities outside the
            vocabulary as `UNK`.
        observed: The observed suffix, its activities outside the vocabulary as `UNK`.
    """

    prefix_activities: tuple[str, ...]
    forecast: data.Forecast
    observed: data.Suffix


@dataclasses.dataclass(frozen=True, slots=True)
class MetricInputs:
    """One prefix's pairing and the values needed to compute its metrics."""

    # The prefix, its forecast, and its observed suffix.
    pairing: Pairing
    # Uniform in [0, 1) breaking PIT ties, seeded by the prefix alone.
    pit_noise: float
    # [K + 1, K + 1] normalized signature kernel between the samples and, last, the observed suffix.
    signature_gram: np.ndarray
    # [K + 1, K + 1] normalized signature kernel between the activities of the samples and, last,
    # of the observed suffix.
    activity_gram: np.ndarray
    # [K] Whether the prefix completed by each sample satisfies the hard Declare model.
    sample_full_conformance: np.ndarray
    # Whether the prefix completed by its observed suffix satisfies the hard Declare model.
    observed_full_conformance: float
    # [K + 1, R] Whether the prefix completed by each sample and, last, by the observed suffix
    # witnesses each soft Declare rule.
    soft_witnesses: np.ndarray

    @classmethod
    def of_batch(
        cls,
        pairings: Sequence[Pairing],
        *,
        hard_checker: declarray.Checker,
        soft_checker: declarray.Checker,
        kernel: signature.SignatureKernel,
        axes: Mapping[str, int],
    ) -> list[Self]:
        """Compute the inputs for a batch of prefixes.

        Args:
            pairings: Prefixes, their forecasts, and their observed suffixes.
            hard_checker: Checks full conformance of each prefix completed by each suffix.
            soft_checker: Checks which soft rules each prefix completed by each suffix witnesses.
            kernel: Signature kernel comparing the samples and observed suffix of each prefix,
                jointly and by their activities alone.
            axes: Each activity name to its signature kernel axis.

        Returns:
            Metric inputs in input order. Empty input gives an empty list.
        """
        if not pairings:
            return []
        traces = _completed_traces(pairings)
        conformances = _per_prefix(hard_checker.check(traces).full, pairings)
        witnesses = _per_prefix(soft_checker.witnesses(traces), pairings)
        grams = kernel.grams(
            [
                [kernel.embed(suffix, axes=axes) for suffix in _samples_then_observed(pairing)]
                for pairing in pairings
            ]
            + [
                [
                    kernel.embed_activities(suffix, axes=axes)
                    for suffix in _samples_then_observed(pairing)
                ]
                for pairing in pairings
            ]
        )
        return [
            cls(
                pairing=pairing,
                pit_noise=_pit_noise(pairing),
                signature_gram=gram,
                activity_gram=activity_gram,
                sample_full_conformance=conformance[:-1],
                observed_full_conformance=float(conformance[-1]),
                soft_witnesses=soft_witnesses,
            )
            for pairing, conformance, soft_witnesses, gram, activity_gram in zip(
                pairings,
                conformances,
                witnesses,
                grams[: len(pairings)],
                grams[len(pairings) :],
                strict=True,
            )
        ]


def _samples_then_observed(pairing: Pairing) -> list[data.Suffix]:
    """One prefix's samples, then its observed suffix."""
    return [*pairing.forecast.samples, pairing.observed]


def _completed_traces(pairings: Sequence[Pairing]) -> list[tuple[str, ...]]:
    """Each prefix completed by each of its samples, then by its observed suffix, over the batch."""
    return [
        pairing.prefix_activities + suffix.activities
        for pairing in pairings
        for suffix in _samples_then_observed(pairing)
    ]


def _per_prefix(values: np.ndarray, pairings: Sequence[Pairing]) -> list[np.ndarray]:
    """Split rows over the batch's completed traces into `[K + 1, ...]` rows per prefix."""
    sizes = [len(pairing.forecast) + 1 for pairing in pairings]
    return np.split(values, np.cumsum(sizes)[:-1])


def _pit_noise(pairing: Pairing) -> float:
    """The uniform breaking one prefix's PIT ties, seeded by the prefix."""
    prefix = pairing.forecast.prefix
    seed = (PIT_SEED, zlib.crc32(prefix.case_id.encode()), prefix.length)
    return float(np.random.default_rng(seed).random())
