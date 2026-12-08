import abc
import dataclasses
import enum
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval.metrics import _pairing as pairing_lib


class Family(enum.StrEnum):
    """A group of related metrics, such as those scoring one quantity."""

    JOINT = 'joint'
    """The activities and times of the suffix together."""
    ACTIVITY = 'activity'
    """The order of the suffix's activities, ignoring time."""
    SUFFIX_LENGTH = 'suffix_length'
    """The number of events left in the case."""
    REMAINING_TIME = 'remaining_time'
    """The time left until the case's last event."""
    CONFORMANCE = 'conformance'
    """Whether the completed case satisfies the Declare model mined on train."""


@dataclasses.dataclass(frozen=True)
class Metric:
    """One column of the scores file.

    Attributes:
        name: The column name.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
    """

    name: str
    proper: bool = False


class FamilyMetrics(abc.ABC):
    """Computes the metrics of one family for a batch of pairings.

    A family computes all its metrics together, so the values they share are computed once.

    Attributes:
        family: The family the metrics are grouped in.
        metrics: The family's metrics, in scores file column order.
    """

    family: ClassVar[Family]
    metrics: ClassVar[tuple[Metric, ...]]

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        """Build the family's metrics from the state a task fitted on train.

        Args:
            task: The task whose fitted state the metrics read.

        Returns:
            FamilyMetrics: The family's metrics, ready to compute.
        """
        del task  # A family that reads no fitted state ignores the task.
        return cls()

    @abc.abstractmethod
    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        """Compute the family's metrics for a batch of pairings.

        Args:
            pairings: The pairings to score, at least one.
            device: The device the signature kernels are solved on.

        Returns:
            dict[str, np.ndarray]: `[B]` float64 value of each metric on each pairing, by metric
            name, in the order of `metrics`.
        """
