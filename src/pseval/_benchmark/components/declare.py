import dataclasses
import functools
import pathlib
from typing import ClassVar, Self

import declarray
import numpy as np

from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.components import base


@dataclasses.dataclass(frozen=True, eq=False)
class DeclareModel(base.Component):
    """The Declare model mined on train, on activity names, whose rules full conformance checks.

    Attributes:
        model: The mined constraints.
    """

    FILE: ClassVar[str] = 'declare.json'

    model: declarray.DeclareModel

    @classmethod
    def fit(cls, splits: splits_lib.Splits, protocol: recipe_lib.Protocol) -> Self:
        """Mine the Declare model on the train split at the protocol's thresholds.

        Args:
            splits: The three splits, of which only train is read.
            protocol: The protocol, setting the `declare_` thresholds.

        Returns:
            DeclareModel: The mined model.
        """
        train = splits.train
        traces = [
            trace.tolist() for trace in np.split(train.activities(), train.case_offsets()[1:-1])
        ]
        return cls(
            model=declarray.mine(
                traces,
                min_support=protocol.declare_min_support,
                min_confidence=protocol.declare_min_confidence,
                max_cardinality=protocol.declare_max_cardinality,
            )
        )

    # Stored in declarray's own format, not as the JSON of the fields.
    def save(self, path: pathlib.Path) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        return cls(model=declarray.DeclareModel.load(path))

    @functools.cached_property
    def checker(self) -> declarray.Checker:
        """A checker of activity name traces against the model, built on first use."""
        return declarray.Checker(self.model)
