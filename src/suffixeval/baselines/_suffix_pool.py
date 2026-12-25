from collections.abc import Sequence

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib
from suffixeval.probabilistic import _forecast as forecast_lib


class SuffixPool:
    """The observed suffixes of every train prefix, which a baseline copies as its samples.

    Attributes:
        train: The train split.
        prefix_refs: Every train prefix, in the order of `train.prefix_refs()`. A pool index is a
            position in it.
    """

    def __init__(self, train: log_lib.Log) -> None:
        """Collect every train prefix.

        Args:
            train: The train split.
        """
        self.train = train
        self.prefix_refs = train.prefix_refs()

    def __len__(self) -> int:
        """How many train suffixes the pool holds."""
        return len(self.prefix_refs)

    def suffix(self, index: int) -> case_lib.Suffix:
        """The observed suffix of train prefix `index`."""
        return self.train.suffix(self.prefix_refs[index])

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
        return [
            forecast_lib.Forecast(
                prefix_ref=prefix_ref, suffixes=[self.suffix(index) for index in row]
            )
            for prefix_ref, row in zip(prefix_refs, chosen.tolist(), strict=True)
        ]
