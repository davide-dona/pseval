import numpy as np

from pseval import _ragged as ragged
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib


class SuffixPool:
    """The observed suffixes of every train prefix, which a baseline copies as its samples.

    Attributes:
        starts: `[N]` int64 first row of each train suffix, in the order of
            `train.prefix_refs()`, which is also the past-the-end row of its prefix.
        stops: `[N]` int64 past-the-end row of each train suffix.
    """

    def __init__(self, train: log_lib.Log) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
        """
        # [events] The activity of every train event
        self._activities = train.activities()
        # [events] The inter-event minutes of every train event
        self._minutes = train.inter_event_minutes()
        self.starts, self.stops = train.suffix_rows()

    def __len__(self) -> int:
        """How many train suffixes the pool holds."""
        return len(self.starts)

    def forecast(self, prefix_ref: log_lib.PrefixRef, chosen: np.ndarray) -> forecast_lib.Forecast:
        """Copy chosen train suffixes as the samples of one prefix.

        Args:
            prefix_ref: The prefix the samples continue.
            chosen: `[K]` the index of the train suffix each sample copies, repeats allowed.

        Returns:
            forecast_lib.Forecast: The `K` copied suffixes, in the order of `chosen`.
        """
        rows, offsets = ragged.gather(starts=self.starts[chosen], stops=self.stops[chosen])
        return forecast_lib.Forecast(
            prefix_ref=prefix_ref,
            activities=self._activities[rows],
            inter_event_minutes=self._minutes[rows],
            offsets=offsets,
        )
