import numpy as np

from pseval import log as log_lib
from pseval import ragged
from pseval.model import forecast as forecast_lib
from pseval.model import protocol

SEED = 42


class Unconditional(protocol.SuffixModel):
    """The unconditional reference model, whose scores every benchmark stores for `skill`.

    It samples real train suffixes regardless of the prefix: each sample is the observed suffix,
    activities and inter-event minutes, of a train prefix drawn uniformly from all of them.
    The resulting forecast is the marginal suffix distribution over train prefixes.
    """

    def __init__(self, train: log_lib.Log, *, seed: int) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
            seed: Seed of the generator every `sample` call draws from.
        """
        self._rng = np.random.default_rng(seed)
        self._activities = train.activities()
        self._minutes = train.inter_event_minutes()
        # [N] The first and the past-the-end event row of each train prefix's suffix.
        self._starts, self._stops = train.suffix_rows()

    def sample(
        self, prefixes: log_lib.PrefixBatch, num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample `num_samples` train suffixes per prefix, independently and with replacement.

        Args:
            prefixes: The prefixes, whose events are ignored.
            num_samples: Samples per prefix.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in batch order.
        """
        # [prefixes * num_samples] The train suffix each sample copies, prefix after prefix.
        chosen = self._rng.integers(len(self._starts), size=len(prefixes) * num_samples)
        # `offsets` is `[prefixes * num_samples + 1]`: where each sample starts among the events.
        rows, offsets = ragged.gather(starts=self._starts[chosen], stops=self._stops[chosen])
        activities, minutes = self._activities[rows], self._minutes[rows]
        forecasts = []
        for index, prefix_ref in enumerate(prefixes.prefix_refs):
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
