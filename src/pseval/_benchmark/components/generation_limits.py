import dataclasses
from typing import ClassVar, Self

import numpy as np

from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.components import base


@dataclasses.dataclass(frozen=True)
class GenerationLimits(base.Component):
    """What a sampled suffix may hold, checked on every forecast a model returns.

    Attributes:
        max_suffix_length: The most events a sample may hold: the longest suffix a case of the
            benchmark has.
    """

    FILE: ClassVar[str] = 'generation_limits.json'

    max_suffix_length: int

    @classmethod
    def fit(cls, splits: splits_lib.Splits, protocol: recipe_lib.Protocol) -> Self:
        """Read the limits off the three splits.

        The only component read off the test split, and only this integer leaves it, so a
        `Benchmark` never reads the test split to check a forecast.

        Args:
            splits: The three splits.
            protocol: The protocol, which the limits do not depend on.

        Returns:
            GenerationLimits: The limits.
        """
        lengths = np.concatenate(
            [np.diff(log.case_offsets()) for log in (splits.train, splits.validation, splits.test)]
        )
        # A prefix holds at least one event, so the longest suffix is the longest case minus one.
        return cls(max_suffix_length=int(lengths.max()) - 1)
