import dataclasses
import functools
import math
from collections.abc import Iterator, Sequence
from typing import NamedTuple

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


class Prefix(NamedTuple):
    """The first `length` events of a case, the rest of the case being its suffix.

    Both prefix and suffix hold at least one event, and a prefix is unique within a split.
    """

    case_id: str
    length: int


class Log:
    """One split of a benchmark, in log units, one row per event."""

    def __init__(
        self, events: pd.DataFrame, *, shortest_prefix_lens: np.ndarray | None = None
    ) -> None:
        """
        Args:
            events: The split's events, each case's rows consecutive and in time order.
            shortest_prefix_lens: `[cases]` the length of each case's shortest scored prefix, in
                case order. 1 for every case when None, so every prefix is scored.
        """
        cases = events[CASE_KEY].astype(str).to_numpy(dtype=object)
        # A case starts at the first row and wherever the case differs from the row before
        starts = np.flatnonzero(np.append(True, cases[1:] != cases[:-1]))
        self._events = events
        # `[cases]` id of each case, in log order.
        self._case_ids = cases[starts]
        # `[cases + 1]` row where each case starts, then the past-the-end row.
        self._offsets = np.append(starts, len(events)).astype(np.int64)
        # `[cases]` length of each case's shortest scored prefix.
        self._shortest_prefix_lens = (
            np.ones(len(starts), np.int64) if shortest_prefix_lens is None else shortest_prefix_lens
        )

    def __len__(self) -> int:
        """How many events the log holds."""
        return len(self._events)

    @property
    def events(self) -> pd.DataFrame:
        """A copy of the events, one row per event."""
        return self._events.copy()

    def inter_event_minutes(self) -> np.ndarray:
        """`[len(self)]` float64 minutes since the previous event of the same case, zero first.

        Draws are spelled in these units, so a model trained on them predicts the scored quantity.
        """
        return self._minutes.copy()

    @property
    def case_offsets(self) -> np.ndarray:
        """`[cases + 1]` int64 rows where each case starts, then the past-the-end row.

        Case `i` is rows `case_offsets[i]:case_offsets[i + 1]` of `events`.
        """
        return self._offsets.copy()

    def prefix_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Every prefix of the split as arrays, in the order of `prefixes`.

        Returns:
            `(case, length)`, each `[prefixes]` int64: the index of the prefix's case, which spans
            rows `case_offsets[case]:case_offsets[case + 1]`, and the events of the prefix.
        """
        counts = np.clip(np.diff(self._offsets) - self._shortest_prefix_lens, a_min=0, a_max=None)
        case = np.repeat(np.arange(len(counts)), counts)
        # The position of each prefix among the prefixes of its case.
        rank = np.arange(len(case)) - np.repeat(np.cumsum(counts) - counts, counts)
        return case, self._shortest_prefix_lens[case] + rank

    def prefixes(self) -> list[Prefix]:
        """Every prefix of the split, case by case in log order, each case's shortest first."""
        case, length = self.prefix_positions()
        return [
            Prefix(case_id, int(prefix_length))
            for case_id, prefix_length in zip(self._case_ids[case], length, strict=True)
        ]

    def batch(self, prefixes: Sequence[Prefix]) -> 'PrefixBatch':
        """Gather the observed events of prefixes of this log, in the order of `prefixes`."""
        rows = [self._rows(prefix) for prefix in prefixes]
        # The leading empty array keeps the concatenation valid when `prefixes` is empty.
        index = np.concatenate([np.zeros(0, np.int64), *(np.arange(*row) for row in rows)])
        lengths = np.fromiter((stop - start for start, stop in rows), np.int64, len(rows))
        return PrefixBatch(
            prefixes=tuple(prefixes),
            events=self._events.iloc[index].reset_index(drop=True),
            offsets=np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)]),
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
            inter_event_time_minutes=self._minutes[stop:end].copy(),
        )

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

    Prefix `i` is `prefixes[i]` and its events are rows `offsets[i]:offsets[i + 1]` of `events`,
    with the columns of the split it is taken from. Nothing past a prefix's last event is included.
    """

    prefixes: tuple[Prefix, ...]
    events: pd.DataFrame
    offsets: np.ndarray  # [N + 1]

    def __len__(self) -> int:
        return len(self.prefixes)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """The events of prefix `index`."""
        return self.events.iloc[self.offsets[index] : self.offsets[index + 1]]


@dataclasses.dataclass(frozen=True, eq=False)
class Suffix:
    """A run of events after a prefix, in log units."""

    # [L] The activity name of each event.
    activities: tuple[str, ...]
    # [L] float64 minutes before each activity, from the previous event and, for the first, from
    # the last prefix event.
    inter_event_time_minutes: np.ndarray

    def __len__(self) -> int:
        return len(self.activities)

    @property
    def remaining_time_minutes(self) -> float:
        """Minutes from the last prefix event to the end of the case, the times summed."""
        return math.fsum(self.inter_event_time_minutes)


@dataclasses.dataclass(frozen=True, eq=False)
class Draw(Suffix):
    """A suffix a model drew for a prefix.

    The activities and times may be any sequences; they are stored as a tuple and a float64 array.
    """

    # Whether the model closed the draw at the length cap without ending it.
    truncated: bool

    def __post_init__(self) -> None:
        if np.shape(self.inter_event_time_minutes) != (len(self.activities),):
            raise ValueError('A draw needs one inter-event time per activity')
        object.__setattr__(self, 'activities', tuple(self.activities))
        object.__setattr__(
            self,
            'inter_event_time_minutes',
            np.asarray(self.inter_event_time_minutes, dtype=np.float64),
        )
        object.__setattr__(self, 'truncated', bool(self.truncated))


@dataclasses.dataclass(frozen=True, eq=False)
class Forecast:
    """A model's draws for one prefix."""

    draws: tuple[Draw, ...]

    def __post_init__(self) -> None:
        if not all(isinstance(draw, Draw) for draw in self.draws):
            raise ValueError('A forecast holds only Draw values')
        object.__setattr__(self, 'draws', tuple(self.draws))

    def __len__(self) -> int:
        """How many draws were taken."""
        return len(self.draws)

    def __iter__(self) -> Iterator[Draw]:
        return iter(self.draws)

    @functools.cached_property
    def activities(self) -> tuple[tuple[str, ...], ...]:
        """[K] The activity names of each draw."""
        return tuple(draw.activities for draw in self.draws)

    @functools.cached_property
    def lengths(self) -> np.ndarray:
        """[K] How many events each draw holds."""
        return np.fromiter(map(len, self.draws), np.int64, len(self))

    @functools.cached_property
    def truncated(self) -> np.ndarray:
        """[K] Whether each draw was closed at the length cap without ending."""
        return np.fromiter((draw.truncated for draw in self.draws), bool, len(self))

    @property
    def remaining_time_minutes(self) -> np.ndarray:
        """[K] Each draw's inter-event minutes summed."""
        return np.fromiter(
            (draw.remaining_time_minutes for draw in self.draws), np.float64, len(self)
        )
