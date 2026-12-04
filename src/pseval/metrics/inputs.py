import dataclasses
import functools
import zlib
from collections.abc import Sequence
from typing import Self

import declarray
import numpy as np
import torch

from pseval import log as log_lib
from pseval import ragged
from pseval.metrics import signature

# Seeds the uniform that breaks PIT ties, together with the prefix.
PIT_SEED = 42


@dataclasses.dataclass(frozen=True, eq=False)
class Pairing:
    """One prefix's samples and the observed suffix they are scored against, in vocabulary codes.

    The `K` samples and, last, the observed suffix are the `K + 1` suffixes of the pairing: suffix
    `k` is events `offsets[k]:offsets[k + 1]` of `codes` and `inter_event_minutes`. Every activity
    outside the vocabulary is coded as `UNK`, on the prefix and on every suffix.

    Attributes:
        prefix_ref: The prefix the suffixes continue.
        prefix_codes: `[P]` int64 vocabulary code of each prefix activity.
        codes: `[E]` int64 vocabulary code of each event of every suffix, suffix after suffix.
        inter_event_minutes: `[E]` float64 minutes before each event, from the previous event of
            its suffix and, for a suffix's first, from the last prefix event.
        offsets: `[K + 2]` int64 event where each suffix starts, then the past-the-end event.
        truncated: `[K]` whether the model closed each sample at the length cap.
    """

    prefix_ref: log_lib.PrefixRef
    prefix_codes: np.ndarray
    codes: np.ndarray
    inter_event_minutes: np.ndarray
    offsets: np.ndarray
    truncated: np.ndarray

    @property
    def num_suffixes(self) -> int:
        """How many suffixes the pairing holds, the samples and the observed suffix."""
        return len(self.offsets) - 1

    @functools.cached_property
    def lengths(self) -> np.ndarray:
        """`[K + 1]` how many events each suffix holds, the observed suffix last."""
        return np.diff(self.offsets)

    @property
    def remaining_time_minutes(self) -> np.ndarray:
        """`[K + 1]` each suffix's inter-event minutes summed exactly, the observed suffix last."""
        return ragged.exact_sums(values=self.inter_event_minutes, offsets=self.offsets)


@dataclasses.dataclass(frozen=True, slots=True)
class MetricInputs:
    """One prefix's pairing and the values needed to compute its metrics."""

    # The prefix, its samples, and its observed suffix.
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
        alphabet: tuple[str, ...],
        device: torch.device,
    ) -> list[Self]:
        """Compute the inputs for a batch of prefixes.

        Args:
            pairings: Prefixes, their samples, and their observed suffixes.
            hard_checker: Checks full conformance of each prefix completed by each suffix.
            soft_checker: Checks which soft rules each prefix completed by each suffix witnesses.
            kernel: Signature kernel comparing the samples and observed suffix of each prefix,
                jointly and by their activities alone.
            alphabet: The activity name of each vocabulary code.
            device: The device the signature kernels are solved on.

        Returns:
            Metric inputs in input order. Empty input gives an empty list.
        """
        if not pairings:
            return []
        # Encoded once, so neither checker hashes an activity name.
        traces = _completed_traces(pairings=pairings, alphabet=alphabet)
        conformances = _per_prefix(values=hard_checker.check(traces).full, pairings=pairings)
        witnesses = _per_prefix(values=soft_checker.witnesses(traces), pairings=pairings)
        codes = np.concatenate([pairing.codes for pairing in pairings])
        minutes = np.concatenate([pairing.inter_event_minutes for pairing in pairings])
        offsets = ragged.offsets(np.concatenate([pairing.lengths for pairing in pairings]))
        signature_grams, activity_grams = kernel.grams(
            embeddings=[
                kernel.embed(codes=codes, minutes=minutes, offsets=offsets),
                kernel.embed_activities(codes=codes, offsets=offsets),
            ],
            groups=ragged.offsets([pairing.num_suffixes for pairing in pairings]),
            device=device,
        )
        return [
            cls(
                pairing=pairing,
                pit_noise=_pit_noise(pairing.prefix_ref),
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
                signature_grams,
                activity_grams,
                strict=True,
            )
        ]


def _completed_traces(pairings: Sequence[Pairing], alphabet: tuple[str, ...]) -> declarray.Traces:
    """Each prefix completed by each of its suffixes, over the batch, as one encoded batch."""
    # Every pairing's prefix codes, then its suffixes' codes, in one table.
    table = np.concatenate(
        [part for pairing in pairings for part in (pairing.prefix_codes, pairing.codes)]
    )
    prefix_lengths = np.fromiter((len(pairing.prefix_codes) for pairing in pairings), np.int64)
    table_sizes = prefix_lengths + np.fromiter(
        (len(pairing.codes) for pairing in pairings), np.int64
    )
    # [T] The pairing each completed trace belongs to, one trace per suffix.
    trace_pairing = ragged.ids(ragged.offsets([pairing.num_suffixes for pairing in pairings]))
    prefix_starts = ragged.offsets(table_sizes)[:-1][trace_pairing]
    prefix_stops = prefix_starts + prefix_lengths[trace_pairing]
    suffix_starts = prefix_stops + np.concatenate([pairing.offsets[:-1] for pairing in pairings])
    suffix_stops = prefix_stops + np.concatenate([pairing.offsets[1:] for pairing in pairings])
    # Each trace gathers its prefix's rows, then its suffix's rows.
    rows, _ = ragged.gather(
        starts=np.column_stack([prefix_starts, suffix_starts]).ravel(),
        stops=np.column_stack([prefix_stops, suffix_stops]).ravel(),
    )
    lengths = (prefix_stops - prefix_starts) + (suffix_stops - suffix_starts)
    return declarray.Traces(codes=table[rows], offsets=ragged.offsets(lengths), alphabet=alphabet)


def _per_prefix(values: np.ndarray, pairings: Sequence[Pairing]) -> list[np.ndarray]:
    """Split rows over the batch's completed traces into `[K + 1, ...]` rows per prefix."""
    sizes = [pairing.num_suffixes for pairing in pairings]
    return np.split(values, ragged.offsets(sizes)[1:-1])


def _pit_noise(prefix_ref: log_lib.PrefixRef) -> float:
    """The uniform breaking one prefix's PIT ties, seeded by the prefix."""
    seed = (PIT_SEED, zlib.crc32(prefix_ref.case_id.encode()), prefix_ref.length)
    return float(np.random.default_rng(seed).random())
