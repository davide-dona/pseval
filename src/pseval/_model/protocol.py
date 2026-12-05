from typing import Protocol, runtime_checkable

from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib


@runtime_checkable
class SuffixModel(Protocol):
    """A model that can sample suffixes for a batch of observed prefixes.

    The model owns its randomness: seed its generator when it is built, as for training.
    """

    def sample(
        self, prefixes: log_lib.PrefixBatch, num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample suffixes for a batch of observed prefixes.

        Args:
            prefixes: The observed prefixes.
            num_samples: Samples per prefix.

        Returns:
            list[forecast_lib.Forecast]: Forecast `i` answers `prefixes.prefix_refs[i]`,
            with `num_samples` suffixes.
        """
        ...
