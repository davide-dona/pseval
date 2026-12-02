import numpy as np

from pseval import data
from pseval import model as model_lib


class Unconditional(model_lib.SuffixModel):
    """The unconditional reference model, whose scores every benchmark stores for `skill`.

    It samples real train suffixes regardless of the prefix: each sample is the observed suffix,
    activities and inter-event minutes, of a train prefix drawn uniformly from all of them.
    The resulting forecast is the marginal suffix distribution over train prefixes.
    """

    def __init__(self, train: data.Log) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
        """
        self._activities = train.activities()
        self._minutes = train.inter_event_minutes()
        # [N] The first and the past-the-end event row of each train prefix's suffix.
        self._starts, self._stops = train.suffix_rows()

    def sample(
        self, prefixes: data.PrefixBatch, num_samples: int, *, seed: int
    ) -> list[data.Forecast]:
        """Sample `num_samples` train suffixes per prefix, independently and with replacement.

        Args:
            prefixes: The prefixes, whose events are ignored.
            num_samples: Samples per prefix.
            seed: Seed of the batch's samples.

        Returns:
            list[data.Forecast]: One forecast per prefix, in batch order.
        """
        chosen = np.random.default_rng(seed).integers(
            len(self._starts), size=(len(prefixes), num_samples)
        )
        return [
            data.Forecast(
                prefix=prefix,
                samples=tuple(
                    data.Suffix(
                        activities=self._activities[self._starts[index] : self._stops[index]],
                        inter_event_minutes=self._minutes[self._starts[index] : self._stops[index]],
                    )
                    for index in row
                ),
            )
            for prefix, row in zip(prefixes.prefixes, chosen, strict=True)
        ]
