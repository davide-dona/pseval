import dataclasses
import functools
from collections.abc import Sequence
from typing import NewType

import numpy as np
import pandas as pd

from pseval import ragged

# The id of a case, unique within a log.
CaseId = NewType('CaseId', str)

# The length of each case's shortest scored prefix, repeated on every event of the case and stored
# on every split. It is 1 except on the test cases running across the split separation, whose
# prefixes ending before it would be predicted with training data from their future. It is
# protocol data, never a model input: `Log` takes it out of the events it keeps.
SHORTEST_PREFIX_LENGTH = 'shortest_prefix_length'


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
        events: The events of every prefix, one after another.
        prefix_offsets: `[prefixes + 1]` int64 row where each prefix starts, then the past-the-end
            row.
    """

    prefix_refs: tuple[PrefixRef, ...]
    events: pd.DataFrame
    prefix_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.prefix_refs)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """The events of prefix `index`."""
        return self.events.iloc[self.prefix_offsets[index] : self.prefix_offsets[index + 1]]


class Log:
    """A log of cases, each a sequence of events, and the prefixes scored on it.

    Its events hold the structural columns `case_id`, `activity`, `resource`, `timestamp`, and
    `inter_event_minutes`, and every other column of the original log under its original name.
    """

    def __init__(self, events: pd.DataFrame) -> None:
        """
        Args:
            events: The split's events, each case's rows consecutive and in time order, with the
                `SHORTEST_PREFIX_LENGTH` column.

        Raises:
            ValueError: If a case's shortest scored prefix length varies across its events or is
                below 1.
        """
        cases = events['case_id'].astype(str).to_numpy(dtype=object)
        # A case starts at the first row and wherever the case differs from the row before
        starts = np.flatnonzero(np.append(True, cases[1:] != cases[:-1]))
        # `[cases + 1]` row where each case starts, then the past-the-end row.
        self._offsets = np.append(starts, len(events)).astype(np.int64)
        # `[cases]` id of each case, in log order.
        self._case_ids = cases[starts]
        shortest = events[SHORTEST_PREFIX_LENGTH].to_numpy(np.int64)
        # `[cases]` length of each case's shortest scored prefix.
        self._shortest_lengths = shortest[starts]
        if np.any(self._shortest_lengths < 1) or np.any(
            shortest != self._shortest_lengths[ragged.ids(self._offsets)]
        ):
            raise ValueError('Each case needs one shortest scored prefix length of at least 1')
        self._events = events.drop(columns=SHORTEST_PREFIX_LENGTH)

    def __len__(self) -> int:
        """How many events the log holds."""
        return len(self._events)

    def events(self) -> pd.DataFrame:
        """A copy of the events, one row per event."""
        return self._events.copy()

    def case_ids(self) -> np.ndarray:
        """`[cases]` the id of every case, in log order."""
        return self._case_ids.copy()

    def activities(self) -> np.ndarray:
        """`[events]` the activity name of every event."""
        return self._activities.copy()

    def inter_event_minutes(self) -> np.ndarray:
        """`[events]` float64 minutes before each event."""
        return self._minutes.copy()

    def case_offsets(self) -> np.ndarray:
        """`[cases + 1]` int64 rows where each case starts."""
        return self._offsets.copy()

    def prefix_refs(self) -> list[PrefixRef]:
        """Reference the scored prefixes of this log, in log order.

        Returns:
            list[PrefixRef]: Every prefix at least as long as its case's shortest scored prefix
            and shorter than its case.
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

    def batch(self, prefix_refs: Sequence[PrefixRef]) -> PrefixBatch:
        """Gather the observed events of prefixes of this log, in the order of `prefix_refs`.

        Args:
            prefix_refs: Prefixes of this log.

        Returns:
            PrefixBatch: The prefixes and their events, nothing past each prefix's last.
        """
        starts = self._offsets[[self._case_index[ref.case_id] for ref in prefix_refs]]
        lengths = np.fromiter((ref.length for ref in prefix_refs), np.int64, len(prefix_refs))
        rows, prefix_offsets = ragged.gather(starts=starts, stops=starts + lengths)
        return PrefixBatch(
            prefix_refs=tuple(prefix_refs),
            events=self._events.iloc[rows].reset_index(drop=True),
            prefix_offsets=prefix_offsets,
        )

    def prefix_activities(self, prefix_ref: PrefixRef) -> np.ndarray:
        """The activity names `[length]` of one prefix."""
        start, stop = self._prefix_bounds(prefix_ref)
        return self._activities[start:stop].copy()

    def suffix_activities(self, prefix_ref: PrefixRef) -> np.ndarray:
        """The activity names `[L]` of the observed suffix following one prefix."""
        start, stop = self._suffix_bounds(prefix_ref)
        return self._activities[start:stop].copy()

    def suffix_inter_event_minutes(self, prefix_ref: PrefixRef) -> np.ndarray:
        """The float64 minutes `[L]` before each event of the observed suffix following one
        prefix, the first from the prefix's last event."""
        start, stop = self._suffix_bounds(prefix_ref)
        return self._minutes[start:stop].copy()

    def suffix_length(self, prefix_ref: PrefixRef) -> int:
        """How many events the observed suffix following one prefix holds."""
        start, stop = self._suffix_bounds(prefix_ref)
        return stop - start

    def _prefix_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Every scored prefix as arrays, in the order of `prefix_refs`.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(case, length)`, each `[prefixes]` int64: the index of
            the prefix's case and the events of the prefix.
        """
        shortest = self._shortest_lengths
        counts = np.clip(np.diff(self._offsets) - shortest, a_min=0, a_max=None)
        prefix_offsets = ragged.offsets(counts)
        case = ragged.ids(prefix_offsets)
        # The position of each prefix among the prefixes of its case.
        rank = ragged.positions(prefix_offsets)
        return case, shortest[case] + rank

    def _prefix_bounds(self, prefix_ref: PrefixRef) -> tuple[int, int]:
        """The `[start, stop)` rows of one prefix."""
        start = int(self._offsets[self._case_index[prefix_ref.case_id]])
        return start, start + int(prefix_ref.length)

    def _suffix_bounds(self, prefix_ref: PrefixRef) -> tuple[int, int]:
        """The `[start, stop)` rows of the observed suffix following one prefix."""
        _, start = self._prefix_bounds(prefix_ref)
        return start, int(self._offsets[self._case_index[prefix_ref.case_id] + 1])

    @functools.cached_property
    def _case_index(self) -> dict[CaseId, int]:
        return {case_id: index for index, case_id in enumerate(self._case_ids)}

    @functools.cached_property
    def _activities(self) -> np.ndarray:
        return self._events['activity'].astype(str).to_numpy(dtype=object)

    @functools.cached_property
    def _minutes(self) -> np.ndarray:
        return self._events['inter_event_minutes'].to_numpy(np.float64)
