import numpy as np

from pseval._benchmark import benchmark as benchmark_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._model import protocol
from pseval.baselines import _suffix_pool as suffix_pool


class Unconditional(protocol.SuffixModel):
    """The unconditional baseline, which ignores the prefix it forecasts, reproducing the
    marginal suffix distribution over train prefixes.
    """

    def __init__(self, benchmark: benchmark_lib.Benchmark, *, seed: int) -> None:
        """Collect the suffix of every train prefix of the benchmark.

        Args:
            benchmark: The benchmark whose train split the baseline copies.
            seed: Seed of the generator every `sample` call draws from.
        """
        self._rng = np.random.default_rng(seed)
        self._pool = suffix_pool.SuffixPool(benchmark.train)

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
        return [
            self._pool.forecast(
                prefix_ref=prefix_ref,
                chosen=self._rng.integers(len(self._pool), size=num_samples),
            )
            for prefix_ref in prefixes.prefix_refs
        ]
