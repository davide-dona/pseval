from collections.abc import Sequence

import numpy as np

from pseval import _ragged as ragged
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib


class SuffixPool:
    """The observed suffixes of every train prefix, which a baseline copies as its samples.

    Attributes:
        activities: `[events]` the activity of every train event.
        starts: `[N]` int64 first row of each train suffix, in the order of
            `train.prefix_refs()`, which is also the past-the-end row of its prefix.
        stops: `[N]` int64 past-the-end row of each train suffix.
    """

    def __init__(self, train: log_lib.Log) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
        """
        self.activities = train.activities()
        # [events] The inter-event minutes of every train event
        self._minutes = train.inter_event_minutes()
        self.starts, self.stops = train.suffix_rows()

    def __len__(self) -> int:
        """How many train suffixes the pool holds."""
        return len(self.starts)

    def forecasts(
        self, prefix_refs: Sequence[log_lib.PrefixRef], chosen: np.ndarray
    ) -> list[forecast_lib.Forecast]:
        """Copy chosen train suffixes as the samples of a batch of prefixes.

        Args:
            prefix_refs: `[n]` the prefixes the samples continue.
            chosen: `[n, K]` int index of the train suffix each sample of each prefix copies,
                repeats allowed.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in the order of `prefix_refs`,
            its `K` copied suffixes in the order of its row of `chosen`.
        """
        num_samples = chosen.shape[1]
        flat = chosen.ravel()
        rows, offsets = ragged.gather(starts=self.starts[flat], stops=self.stops[flat])
        activities, minutes = self.activities[rows], self._minutes[rows]
        forecasts = []
        for index, prefix_ref in enumerate(prefix_refs):
            # [K + 1] The offsets of this prefix's samples among every gathered event
            sample_offsets = offsets[index * num_samples : (index + 1) * num_samples + 1]
            start, stop = sample_offsets[0], sample_offsets[-1]
            forecasts.append(
                forecast_lib.Forecast(
                    prefix_ref=prefix_ref,
                    activities=activities[start:stop],
                    inter_event_minutes=minutes[start:stop],
                    offsets=sample_offsets - start,
                )
            )
        return forecasts
