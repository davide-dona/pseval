import numpy as np

from pseval import ragged
from pseval.log import log as log_lib
from pseval.model import forecast as forecast_lib
from pseval.model import protocol


class Unconditional(protocol.SuffixModel):
    """The unconditional baseline, which ignores the prefix it forecasts, reproducing the
    marginal suffix distribution over train prefixes.
    """

    def __init__(self, train: log_lib.Log, *, seed: int) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
            seed: Seed of the generator every `sample` call draws from.
        """
        self._rng = np.random.default_rng(seed)
        # [N] The activities of every train suffix
        self._activities = train.activities()
        # [N] The inter-event minutes of every train suffix
        self._minutes = train.inter_event_minutes()
        # [N] The start and stop row of every train suffix
        self._starts, self._stops = train.suffix_rows()

    def sample(
        self, prefixes: log_lib.PrefixBatch, num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample `num_samples` train suffixes per prefix, independently and with replacement.

        Args:
            prefixes: a batch of prefixes to forecast
            num_samples: The number of suffixes to sample per prefix.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in batch order.
        """
        forecasts = []
        for prefix_ref in prefixes.prefix_refs:
            # [num_samples] The train suffixes this prefix's samples copy, with replacement.
            chosen = self._rng.integers(len(self._starts), size=num_samples)
            rows, offsets = ragged.gather(starts=self._starts[chosen], stops=self._stops[chosen])
            forecasts.append(
                forecast_lib.Forecast(
                    prefix_ref=prefix_ref,
                    activities=self._activities[rows],
                    inter_event_minutes=self._minutes[rows],
                    offsets=offsets,
                )
            )
        return forecasts
