import numpy as np

from pseval import data
from pseval import model as model_lib


class Unconditional(model_lib.SuffixModel):
    """The unconditional reference model, whose scores every benchmark stores for `skill`.

    It draws real train suffixes regardless of the prefix: each draw is the observed suffix,
    activities and inter-event minutes, of a train prefix drawn uniformly from all of them.
    The resulting forecast is the marginal suffix distribution over train prefixes.
    """

    def __init__(self, train: data.Log) -> None:
        """Collect the suffix of every train prefix."""
        self._activities = train.events[data.ACTIVITY_KEY].astype(str).to_numpy(dtype=object)
        self._minutes = train.inter_event_minutes()
        offsets = train.case_offsets
        case_of_event = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        first = np.zeros(len(train), dtype=bool)
        first[offsets[:-1]] = True
        # [N] The first and the past-the-end event row of each train prefix's suffix. A suffix
        # starts at any event but its case's first and runs to the case's end.
        self._starts = np.flatnonzero(~first)
        self._stops = offsets[1:][case_of_event[~first]]

    def sample(
        self, prefixes: data.PrefixBatch, num_samples: int, *, seed: int
    ) -> list[data.Forecast]:
        """Draw `num_samples` train suffixes per prefix, independently and with replacement."""
        drawn = np.random.default_rng(seed).integers(
            len(self._starts), size=(len(prefixes), num_samples)
        )
        return [
            data.Forecast(
                draws=tuple(
                    data.Draw(
                        activities=self._activities[self._starts[index] : self._stops[index]],
                        inter_event_time_minutes=self._minutes[
                            self._starts[index] : self._stops[index]
                        ],
                        truncated=False,
                    )
                    for index in row
                )
            )
            for row in drawn
        ]
