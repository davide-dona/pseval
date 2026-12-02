import dataclasses
import functools
import math
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

# Canonical names of the structural columns every split carries, following the pm4py naming. A
# dataset's other columns keep the names of its original log.
CASE_KEY = 'case:concept:name'
ACTIVITY_KEY = 'concept:name'
RESOURCE_KEY = 'org:resource'
TIMESTAMP_KEY = 'time:timestamp'
# Minutes since the previous event of the same case, zero at a case's first event.
INTER_EVENT_MINUTES_KEY = 'inter_event_minutes'


@dataclasses.dataclass(frozen=True, slots=True)
class Prefix:
    """The first `length` events of a case, the rest of the case being its suffix.

    Both prefix and suffix hold at least one event, and a prefix is unique within a split.

    Attributes:
        case_id: The case the prefix is taken from.
        length: How many events of the case the prefix holds, at least one.
    """

    case_id: str
    length: int


class Log:
    """One split of a benchmark, in log units, one row per event."""

    def __init__(self, events: pd.DataFrame) -> None:
        """
        Args:
            events: The split's events, each case's rows consecutive and in time order.
        """
        cases = events[CASE_KEY].astype(str).to_numpy(dtype=object)
        # A case starts at the first row and wherever the case differs from the row before
        starts = np.flatnonzero(np.append(True, cases[1:] != cases[:-1]))
        self._events = events
        # `[cases]` id of each case, in log order.
        self._case_ids = cases[starts]
        # `[cases + 1]` row where each case starts, then the past-the-end row.
        self._offsets = np.append(starts, len(events)).astype(np.int64)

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
        """`[len(self)]` the activity name of every event, as Python strings."""
        return self._activities.copy()

    def inter_event_minutes(self) -> np.ndarray:
        """`[len(self)]` float64 minutes since the previous event of the same case, zero first.

        Samples are spelled in these units, so a model trained on them predicts the scored
        quantity.
        """
        return self._minutes.copy()

    def case_offsets(self) -> np.ndarray:
        """`[cases + 1]` int64 rows where each case starts, then the past-the-end row.

        Case `i` is rows `case_offsets()[i]:case_offsets()[i + 1]` of `events()`.
        """
        return self._offsets.copy()

    def prefixes(self, *, shortest_lengths: np.ndarray | None = None) -> list[Prefix]:
        """Every prefix of the log, case by case in log order, each case's shortest first.

        Args:
            shortest_lengths: `[cases]` the length of each case's shortest prefix, in case order.
                1 for every case when None.

        Returns:
            list[Prefix]: Every prefix at least as long as its case's shortest and shorter than
            its case.
        """
        case, length = self._prefix_positions(shortest_lengths)
        return [
            Prefix(case_id=case_id, length=int(prefix_length))
            for case_id, prefix_length in zip(self._case_ids[case], length, strict=True)
        ]

    def suffix_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """The rows of the suffix of every prefix, in the order of `prefixes()`.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(starts, stops)`, each `[prefixes]` int64: the first
            and the past-the-end row of each suffix in `events()`.
        """
        case, length = self._prefix_positions(None)
        return self._offsets[case] + length, self._offsets[case + 1]

    def batch(self, prefixes: Sequence[Prefix]) -> 'PrefixBatch':
        """Gather the observed events of prefixes of this log, in the order of `prefixes`.

        Args:
            prefixes: Prefixes of this log.

        Returns:
            PrefixBatch: The prefixes and their events, nothing past each prefix's last.
        """
        rows = [self._rows(prefix) for prefix in prefixes]
        # The leading empty array keeps the concatenation valid when `prefixes` is empty.
        index = np.concatenate([np.zeros(0, np.int64), *(np.arange(*row) for row in rows)])
        lengths = np.fromiter((stop - start for start, stop in rows), np.int64, len(rows))
        return PrefixBatch(
            prefixes=tuple(prefixes),
            events=self._events.iloc[index].reset_index(drop=True),
            prefix_offsets=np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)]),
        )

    def prefix_activities(self, prefix: Prefix) -> np.ndarray:
        """The activity names `[length]` of one prefix."""
        start, stop = self._rows(prefix)
        return self._activities[start:stop].copy()

    def suffix(self, prefix: Prefix) -> 'Suffix':
        """The observed suffix following one prefix, to the end of its case."""
        _, stop = self._rows(prefix)
        end = self._offsets[self._case_index[prefix.case_id] + 1]
        return Suffix(
            activities=tuple(self._activities[stop:end].tolist()),
            inter_event_minutes=self._minutes[stop:end].copy(),
        )

    def _prefix_positions(
        self, shortest_lengths: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Every prefix as arrays, in the order of `prefixes`.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(case, length)`, each `[prefixes]` int64: the index of
            the prefix's case and the events of the prefix.
        """
        shortest = (
            np.ones(len(self._case_ids), np.int64)
            if shortest_lengths is None
            else (np.asarray(shortest_lengths, dtype=np.int64))
        )
        counts = np.clip(np.diff(self._offsets) - shortest, a_min=0, a_max=None)
        case = np.repeat(np.arange(len(counts)), counts)
        # The position of each prefix among the prefixes of its case.
        rank = np.arange(len(case)) - np.repeat(np.cumsum(counts) - counts, counts)
        return case, shortest[case] + rank

    def _rows(self, prefix: Prefix) -> tuple[int, int]:
        """The `[start, stop)` rows of one prefix."""
        start = int(self._offsets[self._case_index[prefix.case_id]])
        return start, start + int(prefix.length)

    @functools.cached_property
    def _case_index(self) -> dict[str, int]:
        return {case_id: index for index, case_id in enumerate(self._case_ids)}

    @functools.cached_property
    def _activities(self) -> np.ndarray:
        return self._events[ACTIVITY_KEY].astype(str).to_numpy(dtype=object)

    @functools.cached_property
    def _minutes(self) -> np.ndarray:
        return self._events[INTER_EVENT_MINUTES_KEY].to_numpy(np.float64)


@dataclasses.dataclass(frozen=True, eq=False)
class PrefixBatch:
    """Observed prefixes handed to a model, in log units.

    Prefix `i` is `prefixes[i]` and its events are rows `prefix_offsets[i]:prefix_offsets[i + 1]`
    of `events`, with the columns of the split it is taken from. Nothing past a prefix's last event
    is included.

    Attributes:
        prefixes: The prefixes, in the order the model must answer them.
        events: The events of every prefix, one after another.
        prefix_offsets: `[prefixes + 1]` int64 row where each prefix starts, then the past-the-end
            row.
    """

    prefixes: tuple[Prefix, ...]
    events: pd.DataFrame
    prefix_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.prefixes)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """The events of prefix `index`."""
        return self.events.iloc[self.prefix_offsets[index] : self.prefix_offsets[index + 1]]


@dataclasses.dataclass(frozen=True, eq=False)
class Suffix:
    """A run of events after a prefix, in log units: observed, or sampled by a model.

    The activities and times may be given as any sequences; they are stored as a tuple and a
    float64 array.

    Attributes:
        activities: `[L]` the activity name of each event.
        inter_event_minutes: `[L]` float64 minutes before each activity, from the previous event
            and, for the first, from the last prefix event.
        truncated: Whether a model closed the sample at the length cap without ending it. Never
            set on an observed suffix, which always ends its case.
    """

    activities: tuple[str, ...]
    inter_event_minutes: np.ndarray
    truncated: bool = False

    def __post_init__(self) -> None:
        if np.shape(self.inter_event_minutes) != (len(self.activities),):
            raise ValueError('A suffix needs one inter-event time per activity')
        object.__setattr__(self, 'activities', tuple(self.activities))
        object.__setattr__(
            self, 'inter_event_minutes', np.asarray(self.inter_event_minutes, dtype=np.float64)
        )
        object.__setattr__(self, 'truncated', bool(self.truncated))

    def __len__(self) -> int:
        return len(self.activities)

    @property
    def remaining_time_minutes(self) -> float:
        """Minutes from the last prefix event to the end of the case, the times summed."""
        return math.fsum(self.inter_event_minutes)


@dataclasses.dataclass(frozen=True, eq=False)
class Forecast:
    """A model's samples for one prefix.

    Attributes:
        prefix: The prefix the samples continue.
        samples: `[K]` the suffixes the model sampled.
    """

    prefix: Prefix
    samples: tuple[Suffix, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'samples', tuple(self.samples))

    def __len__(self) -> int:
        """How many samples were taken."""
        return len(self.samples)

    def __iter__(self) -> Iterator[Suffix]:
        return iter(self.samples)

    @functools.cached_property
    def activities(self) -> tuple[tuple[str, ...], ...]:
        """`[K]` the activity names of each sample."""
        return tuple(sample.activities for sample in self.samples)

    @functools.cached_property
    def lengths(self) -> np.ndarray:
        """`[K]` how many events each sample holds."""
        return np.fromiter(map(len, self.samples), np.int64, len(self))

    @functools.cached_property
    def truncated(self) -> np.ndarray:
        """`[K]` whether each sample was closed at the length cap without ending."""
        return np.fromiter((sample.truncated for sample in self.samples), bool, len(self))

    @property
    def remaining_time_minutes(self) -> np.ndarray:
        """`[K]` each sample's inter-event minutes summed."""
        return np.fromiter(
            (sample.remaining_time_minutes for sample in self.samples), np.float64, len(self)
        )
