import dataclasses
from collections.abc import Iterable
from typing import Self

import numpy as np

from pseval._scoring import scorer as scorer_lib
from pseval.metrics import _registry as registry


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """Equal-weight means of every metric over a set of prefixes.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: The mean of each metric, by metric name, in `pseval.metrics.metric_names()`
            order.
    """

    prefixes: int
    overall: dict[str, float]

    @classmethod
    def of(cls, scores: Iterable[scorer_lib.Score]) -> Self:
        """Summarize the scores of a set of prefixes, each weighing the same.

        Args:
            scores: The score of each prefix, at least one.

        Returns:
            Summary: The mean of every metric.
        """
        names = registry.metric_names()
        # [N, M] Each prefix's value of each metric.
        values = np.array([[score.values[name] for name in names] for score in scores])
        return cls(
            prefixes=len(values),
            overall={
                name: float(mean) for name, mean in zip(names, values.mean(axis=0), strict=True)
            },
        )
