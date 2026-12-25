from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from suffixeval._log import case as case_lib
from suffixeval.probabilistic import _forecast as forecast_lib


@runtime_checkable
class SuffixModel(Protocol):
    """A model that can sample suffixes for a batch of observed prefixes.

    The model owns its randomness: seed its generator when it is built, as for training.
    """

    def sample(
        self, prefixes: Sequence[case_lib.Prefix], num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample suffixes for a batch of observed prefixes.

        Args:
            prefixes: The observed prefixes.
            num_samples: Samples per prefix.

        Returns:
            list[forecast_lib.Forecast]: Forecast `i` answers `prefixes[i]`, named by
            `PrefixRef.of(prefixes[i])`, with `num_samples` suffixes.
        """
        ...
