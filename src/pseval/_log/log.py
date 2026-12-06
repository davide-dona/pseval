import dataclasses
import functools
from collections.abc import Sequence
from typing import NewType

import numpy as np
import pandas as pd

from pseval import _ragged as ragged

# The id of a case, unique within a log.
CaseId = NewType('CaseId', str)


@dataclasses.dataclass(frozen=True, slots=True)
class PrefixRef:
    """A reference to one prefix of a log: the first `length` events of case `case_id`.

    It names the prefix without holding its events: `Log.batch` gathers those.

    Attributes:
        case_id: The case the prefix is taken from.
        length: The number of events the prefix holds. Together with `case_id`, this uniquely
            identifies the prefix in a log.
    """

    case_id: CaseId
    length: int


@dataclasses.dataclass(frozen=True, eq=False)
class PrefixBatch:
    """Observed prefixes handed to a model.

    Attributes:
        prefix_refs: The prefixes, in the order the model must answer them.
        cases: `[prefixes]` rows, the case row of each prefix, with the columns of `Log.cases`.
        events: The events of every prefix, one after another, with the columns of `Log.events`.
        prefix_offsets: `[prefixes + 1]` int64 row where each prefix starts, then the past-the-end
            row.
    """

    prefix_refs: tuple[PrefixRef, ...]
    cases: pd.DataFrame
    events: pd.DataFrame
    prefix_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.prefix_refs)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """The events of prefix `index`."""
        return self.events.iloc[self.prefix_offsets[index] : self.prefix_offsets[index + 1]]


class Log:
    """A log of cases, each a sequence of events, and the prefixes scored on it.

    A case is one row of `cases()`, holding `case_id`, `case_start`, the timestamp of its first
    event, and the case attributes of the original log under their original names. Its events are
    the rows `case_offsets()[i]` to `case_offsets()[i + 1]` of `events()`, in time order, holding
    the structural columns `activity`, `resource`, and `inter_event_minutes`, and every other
    column of the original log under its original name. Events hold no timestamp: an event's time
    is its case's `case_start` plus the inter-event minutes up to and including it.
    """

    def __init__(
        self,
        cases: pd.DataFrame,
        events: pd.DataFrame,
        case_offsets: np.ndarray,
        shortest_prefix_lengths: np.ndarray,
        longest_prefix_lengths: np.ndarray,
    ) -> None:
        """
        Args:
            cases: `[cases]` rows, one per case in log order, with a `case_id` column.
            events: `[events]` rows, each case's events consecutive and in time order.
            case_offsets: `[cases + 1]` row of `events` where each case starts, then the
                past-the-end row.
            shortest_prefix_lengths: `[cases]` the length of each case's shortest scored prefix.
            longest_prefix_lengths: `[cases]` the length of each case's longest scored prefix. A
                case scores no prefix when it is below the shortest.

        Raises:
            ValueError: If two cases share an id, the offsets do not span the events from row 0,
                a case holds no event, a shortest scored prefix length is below 1, or a longest
                one leaves no event to its suffix.
        """
        if not cases['case_id'].is_unique:
            raise ValueError('Each case needs its own id')
        case_offsets = np.asarray(case_offsets, dtype=np.int64)
        shortest_prefix_lengths = np.asarray(shortest_prefix_lengths, dtype=np.int64)
        longest_prefix_lengths = np.asarray(longest_prefix_lengths, dtype=np.int64)
        if (
            len(case_offsets) != len(cases) + 1
            or case_offsets[0] != 0
            or case_offsets[-1] != len(events)
        ):
            raise ValueError(
                f'{len(case_offsets)} case offsets do not span {len(events)} events from row 0 '
                f'in {len(cases)} cases'
            )
        if np.any(np.diff(case_offsets) < 1):
            raise ValueError('Each case needs at least one event')
        if shortest_prefix_lengths.shape != (len(cases),) or np.any(shortest_prefix_lengths < 1):
            raise ValueError('Each case needs one shortest scored prefix length of at least 1')
        if (
            longest_prefix_lengths.shape != (len(cases),)
            or np.any(longest_prefix_lengths < 0)
            or np.any(longest_prefix_lengths >= np.diff(case_offsets))
        ):
            raise ValueError(
                'Each case needs one longest scored prefix length, from 0 to its length minus 1'
            )
        self._cases = cases.reset_index(drop=True)
        self._events = events.reset_index(drop=True)
        # `[cases + 1]` row where each case starts, then the past-the-end row.
        self._offsets = case_offsets
        # `[cases]` id of each case, in log order.
        self._case_ids = self._cases['case_id'].astype(str).to_numpy(dtype=object)
        # `[cases]` length of each case's shortest scored prefix.
        self._shortest_lengths = shortest_prefix_lengths
        # `[cases]` length of each case's longest scored prefix.
        self._longest_lengths = longest_prefix_lengths

    def cases(self) -> pd.DataFrame:
        """A copy of the cases, one row per case in log order."""
        return self._cases.copy()

    def events(self) -> pd.DataFrame:
        """A copy of the events, one row per event, each case's rows consecutive."""
        return self._events.copy()

    def activities(self) -> np.ndarray:
        """`[events]` the activity name of every event."""
        return self._activities.copy()

    def inter_event_minutes(self) -> np.ndarray:
        """`[events]` float64 minutes before each event."""
        return self._minutes.copy()

    def case_offsets(self) -> np.ndarray:
        """`[cases + 1]` int64 row of `events()` where each case starts, then the past-the-end
        row."""
        return self._offsets.copy()

    def shortest_prefix_lengths(self) -> np.ndarray:
        """`[cases]` int64 length of each case's shortest scored prefix.

        It is 1 except on the test cases running across the split separation, whose prefixes
        ending before it would be predicted with training data from their future.
        """
        return self._shortest_lengths.copy()

    def longest_prefix_lengths(self) -> np.ndarray:
        """`[cases]` int64 length of each case's longest scored prefix.

        It is the case length minus one except on the test cases running into the end of the log,
        whose prefixes ending there would be scored only on the cases short enough to finish.
        """
        return self._longest_lengths.copy()

    def prefix_refs(self) -> list[PrefixRef]:
        """Reference the scored prefixes of this log, in log order.

        Returns:
            list[PrefixRef]: Every prefix at least as long as its case's shortest scored prefix
            and at most as long as its longest.
        """
        case, length = self._prefix_positions()
        return [
            PrefixRef(case_id=CaseId(case_id), length=int(prefix_length))
            for case_id, prefix_length in zip(self._case_ids[case], length, strict=True)
        ]

    def suffix_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """The rows of the suffix of every prefix, in the order of `prefix_refs()`.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(starts, stops)`, each `[prefixes]` int64: the first
            and the past-the-end row of each suffix in `events()`.
        """
        case, length = self._prefix_positions()
        return self._offsets[case] + length, self._offsets[case + 1]

    def prefix_rows(
        self, prefix_refs: Sequence[PrefixRef]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Locate prefixes of this log and their observed suffixes among the rows of `events()`.

        Args:
            prefix_refs: Prefixes of this log.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: `(case_starts, suffix_starts, case_stops)`,
            each `[prefixes]` int64 in the order of `prefix_refs`: the first row of each prefix,
            which is its case's first, the first row of its observed suffix, which is the
            past-the-end row of the prefix, and the past-the-end row of its case.
        """
        return self._prefix_rows(
            prefix_refs=prefix_refs, case_index=self._case_indices(prefix_refs)
        )

    def batch(self, prefix_refs: Sequence[PrefixRef]) -> PrefixBatch:
        """Gather the observed events of prefixes of this log, in the order of `prefix_refs`.

        Args:
            prefix_refs: Prefixes of this log.

        Returns:
            PrefixBatch: The prefixes and their events, nothing past each prefix's last.
        """
        case_index = self._case_indices(prefix_refs)
        case_starts, suffix_starts, _ = self._prefix_rows(
            prefix_refs=prefix_refs, case_index=case_index
        )
        rows, prefix_offsets = ragged.gather(starts=case_starts, stops=suffix_starts)
        return PrefixBatch(
            prefix_refs=tuple(prefix_refs),
            cases=self._cases.iloc[case_index].reset_index(drop=True),
            events=self._events.iloc[rows].reset_index(drop=True),
            prefix_offsets=prefix_offsets,
        )

    def _case_indices(self, prefix_refs: Sequence[PrefixRef]) -> np.ndarray:
        """`[prefixes]` int64 index of each prefix's case, in log order."""
        return np.fromiter(
            (self._case_index[ref.case_id] for ref in prefix_refs), np.int64, len(prefix_refs)
        )

    def _prefix_rows(
        self, prefix_refs: Sequence[PrefixRef], case_index: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The `prefix_rows` of prefixes whose cases are at `case_index`."""
        case_starts = self._offsets[case_index]
        lengths = np.fromiter((ref.length for ref in prefix_refs), np.int64, len(prefix_refs))
        return case_starts, case_starts + lengths, self._offsets[case_index + 1]

    def _prefix_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Every scored prefix as arrays, in the order of `prefix_refs`.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(case, length)`, each `[prefixes]` int64: the index of
            the prefix's case and the events of the prefix.
        """
        shortest = self._shortest_lengths
        counts = np.clip(self._longest_lengths - shortest + 1, a_min=0, a_max=None)
        prefix_offsets = ragged.offsets(counts)
        case = ragged.ids(prefix_offsets)
        # The position of each prefix among the prefixes of its case.
        rank = ragged.positions(prefix_offsets)
        return case, shortest[case] + rank

    @functools.cached_property
    def _case_index(self) -> dict[CaseId, int]:
        return {case_id: index for index, case_id in enumerate(self._case_ids)}

    @functools.cached_property
    def _activities(self) -> np.ndarray:
        return self._events['activity'].astype(str).to_numpy(dtype=object)

    @functools.cached_property
    def _minutes(self) -> np.ndarray:
        return self._events['inter_event_minutes'].to_numpy(np.float64)
