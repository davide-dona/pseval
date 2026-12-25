import collections
import dataclasses
import pathlib
from collections.abc import Iterator, Sequence
from typing import ClassVar, Self

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein

from suffixeval import _artifact as artifact
from suffixeval._log import case as case_lib
from suffixeval._task import splits as splits_lib


@dataclasses.dataclass(frozen=True)
class Statistics:
    """The statistics of a task's log, which describe its data and never affect a score.

    Every field covers the cases of the three splits together, except `num_original_cases` and
    `num_test_prefixes`.

    The last three fields measure how differently cases continue after the same prefix. They
    compare activities alone, and count every prefix of every case once, except the whole case.
    A prefix is shared when another case starts with the same activities and continues past them.

    Attributes:
        num_original_cases: The cases of the original log, before any is filtered out.
        num_cases: The cases of the three splits.
        num_events: Their events.
        num_variants: Their distinct activity sequences.
        num_activities: Their distinct activities.
        mean_case_length: The mean number of events of a case.
        std_case_length: The standard deviation of the number of events of a case.
        num_test_prefixes: The scored prefixes of the test split.
        shared_prefix_rate: The share of prefixes that are shared, in [0, 1].
        suffix_divergence: The probability that another case sharing the prefix continues with
            different activities, averaged over the shared prefixes, in [0, 1]. None if no prefix
            is shared.
        suffix_distance: The mean normalized Damerau-Levenshtein distance from the activities a
            case continues with to those of another case sharing the prefix, averaged over the
            shared prefixes, in [0, 1]. None if no prefix is shared.
    """

    FILE: ClassVar[str] = 'statistics.json'

    num_original_cases: int
    num_cases: int
    num_events: int
    num_variants: int
    num_activities: int
    mean_case_length: float
    std_case_length: float
    num_test_prefixes: int
    shared_prefix_rate: float
    suffix_divergence: float | None
    suffix_distance: float | None

    @classmethod
    def of(cls, splits: splits_lib.Splits, *, num_original_cases: int) -> Self:
        """Measure the statistics of a task's splits.

        Args:
            splits: The task's splits.
            num_original_cases: The cases of the original log, before any is filtered out.

        Returns:
            Statistics: The statistics.
        """
        cases = [*splits.train.cases, *splits.validation.cases, *splits.test.cases]
        lengths = np.array([len(case) for case in cases])
        variants = _Variants.of(cases)
        variation = _SuffixVariation.of(variants)
        return cls(
            num_original_cases=num_original_cases,
            num_cases=len(cases),
            num_events=int(lengths.sum()),
            num_variants=len(variants.sequences),
            num_activities=len({code for sequence in variants.sequences for code in sequence}),
            mean_case_length=float(lengths.mean()),
            std_case_length=float(lengths.std()),
            num_test_prefixes=len(splits.test.prefix_refs()),
            shared_prefix_rate=variation.shared_prefix_rate,
            suffix_divergence=variation.divergence,
            suffix_distance=variation.distance,
        )

    def save(self, path: pathlib.Path) -> None:
        """Write the statistics as JSON.

        Args:
            path: The destination file.
        """
        artifact.write_json(path=path, payload=dataclasses.asdict(self))

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read statistics written by `save`.

        Args:
            path: The statistics file.

        Returns:
            Statistics: The stored statistics.
        """
        return cls(**artifact.read_json(path))


@dataclasses.dataclass(frozen=True, eq=False)
class _Variants:
    """The distinct activity sequences of some cases, sorted, so that the ones sharing a prefix
    are next to each other.

    Attributes:
        sequences: The `V` sequences, each activity as an integer code.
        lengths: `[V]` int64 events of each sequence.
        counts: `[V]` int64 cases following each sequence.
    """

    sequences: list[tuple[int, ...]]
    lengths: np.ndarray
    counts: np.ndarray

    @classmethod
    def of(cls, cases: Sequence[case_lib.Case]) -> Self:
        """Gather the variants of some cases.

        Args:
            cases: The cases.

        Returns:
            _Variants: Their variants.
        """
        codes: dict[str, int] = {}
        counts = collections.Counter(
            tuple(codes.setdefault(activity, len(codes)) for activity in case.activities)
            for case in cases
        )
        sequences = sorted(counts)
        return cls(
            sequences=sequences,
            lengths=np.array([len(sequence) for sequence in sequences]),
            counts=np.array([counts[sequence] for sequence in sequences]),
        )

    def prefix_groups(self) -> Iterator[tuple[int, slice]]:
        """Group the variants by each prefix they continue past.

        Yields:
            tuple[int, slice]: The length of a prefix, and the variants that start with it and
            hold at least one more event.
        """
        groups = [(0, slice(0, len(self.sequences)))]
        while groups:
            length, group = groups.pop()
            if length > 0:
                yield length, group
            # The variants of the group by their next activity, each run sharing a longer prefix.
            following = np.array([sequence[length] for sequence in self.sequences[group]])
            bounds = [0, *(np.flatnonzero(np.diff(following)) + 1).tolist(), len(following)]
            for first, stop in zip(bounds[:-1], bounds[1:], strict=True):
                start = group.start + first
                # The variant ending at the longer prefix sorts first and does not continue.
                if self.lengths[start] == length + 1:
                    start += 1
                if start < group.start + stop:
                    groups.append((length + 1, slice(start, group.start + stop)))


@dataclasses.dataclass(frozen=True)
class _SuffixVariation:
    """How differently cases continue after the same prefix, as `Statistics` defines it."""

    shared_prefix_rate: float
    divergence: float | None
    distance: float | None

    @classmethod
    def of(cls, variants: _Variants) -> Self:
        """Compare the suffixes of every two cases sharing a prefix.

        Args:
            variants: The variants of the cases.

        Returns:
            _SuffixVariation: The variation, exact rather than sampled.
        """
        # [V, V] Edits between whole variants. Dropping a prefix two variants share leaves their
        # edits unchanged, so this one matrix holds the edits between their suffixes too.
        edits = process.cdist(
            queries=variants.sequences,
            choices=variants.sequences,
            scorer=DamerauLevenshtein.distance,
            dtype=np.uint16,
            workers=-1,
        )
        num_shared, divergence, distance = 0, 0.0, 0.0
        for length, group in variants.prefix_groups():
            counts = variants.counts[group]
            num_cases = int(counts.sum())
            if num_cases < 2:
                continue
            num_shared += num_cases
            # Each case is compared with the `num_cases - 1` others.
            divergence += float(counts @ (num_cases - counts)) / (num_cases - 1)
            suffix_lengths = variants.lengths[group] - length
            # One row at a time, since a group can hold most of the variants of the log.
            total = sum(
                count * float((row / np.maximum(suffix_lengths, suffix_length)) @ counts)
                for count, suffix_length, row in zip(
                    counts.tolist(), suffix_lengths.tolist(), edits[group, group], strict=True
                )
            )
            distance += total / (num_cases - 1)
        # Every prefix of a case except the whole case.
        num_prefixes = int(variants.counts @ (variants.lengths - 1))
        return cls(
            shared_prefix_rate=num_shared / num_prefixes,
            divergence=divergence / num_shared if num_shared else None,
            distance=distance / num_shared if num_shared else None,
        )
