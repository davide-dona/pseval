import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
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


class Cut(NamedTuple):
    """Where a case is cut: its first `prefix_len` events are the prefix, the rest the suffix.

    Both hold at least one event, and a cut identifies its prefix within a split.
    """

    case_id: str
    prefix_len: int


class Log:
    """One split of a benchmark, in log units, one row per event."""

    def __init__(self, events: pd.DataFrame, *, prefix_starts: np.ndarray | None = None) -> None:
        """
        Args:
            events: The split's events, each case's rows consecutive and in time order.
            prefix_starts: `[cases]` the first cut of each case, in case order. Every cut of
                every case when None.
        """
        cases = events[CASE_KEY].astype(str).to_numpy(dtype=object)
        # A case starts at the first row and wherever the case differs from the row before
        starts = np.flatnonzero(np.append(True, cases[1:] != cases[:-1]))
        self._events = events
        # `[cases]` id of each case, in log order.
        self._case_ids = cases[starts]
        # `[cases + 1]` row where each case starts, then the past-the-end row.
        self._offsets = np.append(starts, len(events)).astype(np.int64)
        # `[cases]` length of each case's shortest cut.
        self._prefix_starts = (
            np.ones(len(starts), np.int64) if prefix_starts is None else prefix_starts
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

    def cut_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Every cut of the split as arrays, in the order of `cuts`.

        Returns:
            `(case, prefix_len)`, each `[cuts]` int64: the index of the cut's case, which spans
            rows `case_offsets[case]:case_offsets[case + 1]`, and the events of its prefix.
        """
        counts = np.clip(np.diff(self._offsets) - self._prefix_starts, a_min=0, a_max=None)
        case = np.repeat(np.arange(len(counts)), counts)
        # The position of each cut among the cuts of its case.
        rank = np.arange(len(case)) - np.repeat(np.cumsum(counts) - counts, counts)
        return case, self._prefix_starts[case] + rank

    def cuts(self) -> list[Cut]:
        """Every cut of the split, case by case in log order, each case's by ascending length."""
        case, prefix_len = self.cut_positions()
        return [
            Cut(case_id, int(length))
            for case_id, length in zip(self._case_ids[case], prefix_len, strict=True)
        ]

    def prefixes(self, cuts: Sequence[Cut]) -> 'PrefixBatch':
        """Gather the observed events of each prefix, in the order of `cuts`, cuts of this log."""
        rows = [self._rows(cut) for cut in cuts]
        # The leading empty array keeps the concatenation valid when `cuts` is empty.
        index = np.concatenate([np.zeros(0, np.int64), *(np.arange(*row) for row in rows)])
        lengths = np.fromiter((stop - start for start, stop in rows), np.int64, len(rows))
        return PrefixBatch(
            cuts=tuple(cuts),
            events=self._events.iloc[index].reset_index(drop=True),
            offsets=np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)]),
        )

    def prefix_activities(self, cut: Cut) -> np.ndarray:
        """The activity names `[prefix_len]` of one prefix."""
        start, stop = self._rows(cut)
        return self._activities[start:stop].copy()

    def suffix_trace(self, cut: Cut) -> tuple[np.ndarray, np.ndarray]:
        """The activity names `[L]` and inter-event minutes `[L]` of one prefix's suffix."""
        _, stop = self._rows(cut)
        end = self._offsets[self._case_index[cut.case_id] + 1]
        return self._activities[stop:end].copy(), self._minutes[stop:end].copy()

    def _rows(self, cut: Cut) -> tuple[int, int]:
        """The `[start, stop)` rows of one prefix."""
        start = int(self._offsets[self._case_index[cut.case_id]])
        return start, start + int(cut.prefix_len)

    @cached_property
    def _case_index(self) -> dict[str, int]:
        return {case_id: index for index, case_id in enumerate(self._case_ids)}

    @cached_property
    def _activities(self) -> np.ndarray:
        return self._events[ACTIVITY_KEY].astype(str).to_numpy(dtype=object)

    @cached_property
    def _minutes(self) -> np.ndarray:
        return self._events[INTER_EVENT_MINUTES_KEY].to_numpy(np.float64)


@dataclass(frozen=True, eq=False)
class PrefixBatch:
    """Observed prefixes handed to a model, in log units.

    Prefix `i` is `cuts[i]` and its events are rows `offsets[i]:offsets[i + 1]` of `events`, with
    the columns of the split it is cut from. Nothing past a prefix's last event is included.
    """

    cuts: tuple[Cut, ...]
    events: pd.DataFrame
    offsets: np.ndarray  # [N + 1]

    def __len__(self) -> int:
        return len(self.cuts)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """The events of prefix `index`."""
        return self.events.iloc[self.offsets[index] : self.offsets[index + 1]]


@dataclass(frozen=True, eq=False)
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


@dataclass(frozen=True, eq=False)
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


@dataclass(frozen=True, eq=False)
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

    @cached_property
    def activities(self) -> tuple[tuple[str, ...], ...]:
        """[K] The activity names of each draw."""
        return tuple(draw.activities for draw in self.draws)

    @cached_property
    def lengths(self) -> np.ndarray:
        """[K] How many events each draw holds."""
        return np.fromiter(map(len, self.draws), np.int64, len(self))

    @cached_property
    def truncated(self) -> np.ndarray:
        """[K] Whether each draw was closed at the length cap without ending."""
        return np.fromiter((draw.truncated for draw in self.draws), bool, len(self))

    @property
    def remaining_time_minutes(self) -> np.ndarray:
        """[K] Each draw's inter-event minutes summed."""
        return np.fromiter(
            (draw.remaining_time_minutes for draw in self.draws), np.float64, len(self)
        )
