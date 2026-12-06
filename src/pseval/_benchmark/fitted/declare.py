import dataclasses
import functools
import pathlib
from typing import ClassVar, Self

import declarray
import numpy as np

from pseval._benchmark import recipe as recipe_lib
from pseval._log import log as log_lib


@dataclasses.dataclass(frozen=True, eq=False)
class DeclareModel:
    """The Declare model mined on train, on activity names, whose rules full conformance checks.

    Stored in declarray's own format.

    Attributes:
        model: The mined constraints.
    """

    FILE: ClassVar[str] = 'declare.json'

    model: declarray.DeclareModel

    @classmethod
    def fit(cls, train: log_lib.Log, protocol: recipe_lib.Protocol) -> Self:
        """Mine the Declare model on the train split at the protocol's thresholds.

        Args:
            train: The train split.
            protocol: The protocol, setting the `declare_` thresholds.

        Returns:
            DeclareModel: The mined model.
        """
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

    def save(self, path: pathlib.Path) -> None:
        """Write the model to `path`.

        Args:
            path: The destination file.
        """
        self.model.save(path)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a model written by `save`.

        Args:
            path: The model's file.

        Returns:
            DeclareModel: The stored model.
        """
        return cls(model=declarray.DeclareModel.load(path))

    @functools.cached_property
    def checker(self) -> declarray.Checker:
        """A checker of activity name traces against the model, built on first use."""
        return declarray.Checker(self.model)
