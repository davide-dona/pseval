import dataclasses
import functools
import pathlib
from typing import ClassVar, Self

import declarray
import numpy as np

from suffixeval._log import log as log_lib
from suffixeval._task import recipe as recipe_lib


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
        return cls(
            model=declarray.mine(
                [case.activities.tolist() for case in train.cases],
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

    def conformance_rate(self, log: log_lib.Log) -> float:
        """The share of a log's scored prefixes whose case satisfies the model.

        A case counts once per scored prefix, so the rate is weighted as a mean over scored
        prefixes is.

        Args:
            log: A log with at least one scored prefix.

        Returns:
            float: The rate, in [0, 1].
        """
        scored = [case for case in log.cases if log.scored_prefix_lengths[case.case_id]]
        full = self.checker.check([case.activities for case in scored]).full
        weights = [len(log.scored_prefix_lengths[case.case_id]) for case in scored]
        return float(np.average(np.asarray(full, dtype=bool), weights=weights))
