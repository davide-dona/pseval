import dataclasses
from collections.abc import Iterable
from typing import Self

import numpy as np

from suffixeval._scoring import scorer as scorer_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """Equal-weight means of every metric over a set of prefixes.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: The mean of each metric, by metric name.
    """

    prefixes: int
    overall: dict[str, float]

    @classmethod
    def of(cls, scores: Iterable[scorer_lib.Score]) -> Self:
        """Summarize the scores of a set of prefixes, each weighing the same.

        Args:
            scores: The score of each prefix, at least one, all holding the same metrics.

        Returns:
            Summary: The mean of every metric.

        Raises:
            ValueError: If there is no score, or if two scores hold different metrics, as a point
                and a probabilistic one do.
        """
        scores = iter(scores)
        first = next(scores, None)
        if first is None:
            raise ValueError('A summary needs at least one score')
        names = tuple(first.values)
        rows = [list(first.values.values())]
        for score in scores:
            if score.values.keys() != first.values.keys():
                raise ValueError('A summary needs scores that all hold the same metrics')
            rows.append([score.values[name] for name in names])
        # [N, M] Each prefix's value of each metric.
        values = np.array(rows)
        return cls(
            prefixes=len(values),
            overall={
                name: float(mean) for name, mean in zip(names, values.mean(axis=0), strict=True)
            },
        )
