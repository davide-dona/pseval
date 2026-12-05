import dataclasses
import functools
from collections.abc import Iterator, Sequence
from typing import Self

import numpy as np

from pseval import _ragged as ragged
from pseval._log import log as log_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Suffix:
    """A run of events after a prefix, in log units.

    Attributes:
        activities: `[L]` the activity name of each event.
        inter_event_minutes: `[L]` float64 finite, non-negative minutes before each activity,
            from the previous event and, for the first, from the last prefix event.
    """

    activities: np.ndarray
    inter_event_minutes: np.ndarray

    def __post_init__(self) -> None:
        activities, minutes = _events(self.activities, self.inter_event_minutes)
        object.__setattr__(self, 'activities', activities)
        object.__setattr__(self, 'inter_event_minutes', minutes)

    def __len__(self) -> int:
        return len(self.activities)


@dataclasses.dataclass(frozen=True, eq=False)
class Forecast:
    """A model's samples for one prefix, every sample's events stored one after another.

    Attributes:
        prefix_ref: The prefix the samples continue.
        activities: `[E]` the activity name of every event of every sample, sample after sample.
        inter_event_minutes: `[E]` float64 finite, non-negative minutes before each event, from
            the previous event of its sample and, for a sample's first, from the last prefix event.
        offsets: `[K + 1]` int64 event where each sample starts, then the past-the-end event.
        truncated: `[K]` whether the model closed each sample at the length cap without ending
            it. No sample is truncated when None.
    """

    prefix_ref: log_lib.PrefixRef
    activities: np.ndarray
    inter_event_minutes: np.ndarray
    offsets: np.ndarray
    truncated: np.ndarray | None = None

    def __post_init__(self) -> None:
        activities, minutes = _events(self.activities, self.inter_event_minutes)
        offsets = np.asarray(self.offsets, dtype=np.int64)
        if (
            offsets.ndim != 1
            or len(offsets) == 0
            or offsets[0] != 0
            or offsets[-1] != len(activities)
            or (np.diff(offsets) < 0).any()
        ):
            raise ValueError('The offsets of a forecast rise from 0 to its number of events')
        num_samples = len(offsets) - 1
        truncated = (
            np.zeros(num_samples, dtype=bool)
            if self.truncated is None
            else np.asarray(self.truncated, dtype=bool)
        )
        if truncated.shape != (num_samples,):
            raise ValueError('A forecast needs one truncation flag per sample')
        object.__setattr__(self, 'activities', activities)
        object.__setattr__(self, 'inter_event_minutes', minutes)
        object.__setattr__(self, 'offsets', offsets)
        object.__setattr__(self, 'truncated', truncated)

    @classmethod
    def from_suffixes(
        cls,
        prefix_ref: log_lib.PrefixRef,
        suffixes: Sequence[Suffix],
        truncated: Sequence[bool] | np.ndarray | None = None,
    ) -> Self:
        """Gather separately built samples into one forecast.

        Args:
            prefix_ref: The prefix the samples continue.
            suffixes: `[K]` the samples.
            truncated: `[K]` whether each sample was closed at the length cap, None for none.

        Returns:
            Forecast: The samples, in order.
        """
        lengths = np.fromiter(map(len, suffixes), np.int64, len(suffixes))
        return cls(
            prefix_ref=prefix_ref,
            # The leading empty arrays keep the concatenation valid when there is no sample.
            activities=np.concatenate(
                [np.zeros(0, object), *(suffix.activities for suffix in suffixes)]
            ),
            inter_event_minutes=np.concatenate(
                [np.zeros(0), *(suffix.inter_event_minutes for suffix in suffixes)]
            ),
            offsets=ragged.offsets(lengths),
            truncated=truncated,
        )

    @classmethod
    def from_padded(
        cls,
        prefix_ref: log_lib.PrefixRef,
        activities: np.ndarray,
        inter_event_minutes: np.ndarray,
        lengths: np.ndarray,
        truncated: np.ndarray | None = None,
    ) -> Self:
        """Build a forecast from padded samples, as a batched sampler produces them.

        Args:
            prefix_ref: The prefix the samples continue.
            activities: `[K, L]` the activity names of each sample, row `k` holding sample `k`
                in its first `lengths[k]` entries and padding after them.
            inter_event_minutes: `[K, L]` the minutes before each activity, padded likewise.
            lengths: `[K]` how many events each sample holds, at most `L`.
            truncated: `[K]` whether each sample was closed at the length cap, None for none.

        Returns:
            Forecast: The samples, their padding dropped.

        Raises:
            ValueError: If the arrays' shapes disagree or a length lies outside `[0, L]`.
        """
        activities = np.asarray(activities, dtype=object)
        inter_event_minutes = np.asarray(inter_event_minutes, dtype=np.float64)
        lengths = np.asarray(lengths, dtype=np.int64)
        if (
            activities.ndim != 2
            or inter_event_minutes.shape != activities.shape
            or lengths.shape != activities.shape[:1]
        ):
            raise ValueError('Padded samples need [K, L] names and times and [K] lengths')
        if ((lengths < 0) | (lengths > activities.shape[1])).any():
            raise ValueError(f'Each sample length lies in [0, {activities.shape[1]}]')
        # [K, L] Whether each entry belongs to its sample, so row-major order keeps samples whole.
        kept = np.arange(activities.shape[1]) < lengths[:, None]
        return cls(
            prefix_ref=prefix_ref,
            activities=activities[kept],
            inter_event_minutes=inter_event_minutes[kept],
            offsets=ragged.offsets(lengths),
            truncated=truncated,
        )

    def __len__(self) -> int:
        """How many samples were taken."""
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> Suffix:
        """Sample `index`, as views of the forecast's arrays."""
        # Normalizes a negative index and raises IndexError outside the samples.
        index = range(len(self))[index]
        start, stop = self.offsets[index], self.offsets[index + 1]
        return Suffix(
            activities=self.activities[start:stop],
            inter_event_minutes=self.inter_event_minutes[start:stop],
        )

    def __iter__(self) -> Iterator[Suffix]:
        return (self[index] for index in range(len(self)))

    @functools.cached_property
    def lengths(self) -> np.ndarray:
        """`[K]` how many events each sample holds."""
        return np.diff(self.offsets)


def _events(
    activities: Sequence[str] | np.ndarray, inter_event_minutes: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Store a run of events as an object array of names and float64 times.

    Args:
        activities: `[N]` the activity names, as any sequence or array of strings.
        inter_event_minutes: `[N]` the minutes before each activity, as any sequence or array.

    Returns:
        tuple[np.ndarray, np.ndarray]: `(activities, inter_event_minutes)`: the `[N]` names as an
        object array and the `[N]` float64 times.

    Raises:
        ValueError: If the names do not form one dimension, the times do not match them, or a
            time is negative or non-finite.
    """
    names = np.asarray(activities, dtype=object)
    if names.ndim != 1:
        raise ValueError('Activity names form one dimension')
    minutes = np.asarray(inter_event_minutes, dtype=np.float64)
    if minutes.shape != names.shape:
        raise ValueError('Events need one inter-event time per activity')
    if not np.isfinite(minutes).all() or (minutes < 0).any():
        raise ValueError('Inter-event times are finite and non-negative')
    return names, minutes
