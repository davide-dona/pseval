from collections.abc import Sequence

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib
from suffixeval._task import task as task_lib
from suffixeval.baselines import _suffix_pool as suffix_pool
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic import _model as model_lib


class Unconditional(model_lib.SuffixModel):
    """The unconditional baseline, which ignores the prefix it forecasts, reproducing the
    marginal suffix distribution over train prefixes.
    """

    def __init__(self, task: task_lib.Task, *, seed: int) -> None:
        """Collect the suffix of every train prefix of the task.

        Args:
            task: The task whose train split the baseline copies.
            seed: Seed of the generator every `sample` call draws from.
        """
        self._rng = np.random.default_rng(seed)
        self._pool = suffix_pool.SuffixPool(task.train)

    def sample(
        self, prefixes: Sequence[case_lib.Prefix], num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample `num_samples` train suffixes per prefix, independently and with replacement.

        Args:
            prefixes: a batch of prefixes to forecast
            num_samples: The number of suffixes to sample per prefix.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in batch order.
        """
        chosen = self._rng.integers(len(self._pool), size=(len(prefixes), num_samples))
        return self._pool.forecasts(
            prefix_refs=[log_lib.PrefixRef.of(prefix) for prefix in prefixes], chosen=chosen
        )
