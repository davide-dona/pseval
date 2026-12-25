import dataclasses
import functools
from collections.abc import Iterator, Sequence
from typing import Self

import numpy as np

from suffixeval._log import log as log_lib
from suffixeval._model import answers as answers_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Forecast:
    """A model's samples for one prefix.

    Attributes:
        prefix_ref: The prefix the samples continue.
        suffixes: `[K]` the samples, in order.
    """

    prefix_ref: log_lib.PrefixRef
    suffixes: Sequence[answers_lib.PredictedSuffix]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'suffixes', tuple(self.suffixes))

    @classmethod
    def from_padded(
        cls,
        prefix_ref: log_lib.PrefixRef,
        activities: np.ndarray,
        inter_event_minutes: np.ndarray,
        lengths: np.ndarray,
    ) -> Self:
        """Build a forecast from padded samples, as a batched sampler produces them.

        Args:
            prefix_ref: The prefix the samples continue.
            activities: `[K, L]` the activity names of each sample, row `k` holding sample `k`
                in its first `lengths[k]` entries and padding after them.
            inter_event_minutes: `[K, L]` the minutes before each activity, padded likewise.
            lengths: `[K]` how many events each sample holds, at most `L`.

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
        return cls(
            prefix_ref=prefix_ref,
            suffixes=[
                answers_lib.PredictedSuffix(
                    activities=names[:length], inter_event_minutes=minutes[:length]
                )
                for names, minutes, length in zip(
                    activities, inter_event_minutes, lengths.tolist(), strict=True
                )
            ],
        )

    def __len__(self) -> int:
        """How many samples were taken."""
        return len(self.suffixes)

    def __getitem__(self, index: int) -> answers_lib.PredictedSuffix:
        """Sample `index`."""
        return self.suffixes[index]

    def __iter__(self) -> Iterator[answers_lib.PredictedSuffix]:
        return iter(self.suffixes)

    @functools.cached_property
    def lengths(self) -> np.ndarray:
        """`[K]` int64 how many events each sample holds."""
        return np.fromiter(map(len, self.suffixes), np.int64, len(self.suffixes))
