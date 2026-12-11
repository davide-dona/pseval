import abc
import enum
from collections.abc import Sequence
from typing import ClassVar, NamedTuple, Self

import torch

from pseval._task import task as task_lib
from pseval.metrics import _pair as pair_lib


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


class Metric(NamedTuple):
    """One metric of a family.

    Attributes:
        name: The metric's name, its column in the scores file.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
    """

    name: str
    proper: bool


class FamilyMetrics(abc.ABC):
    """Computes the metrics of one family for a batch of forecast pairs at once.

    Attributes:
        metrics: The family's metrics, in scores file column order.
    """

    metrics: ClassVar[tuple[Metric, ...]]

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        """Build the family's metrics from the state a task fitted on train.

        Args:
            task: The task whose fitted state the metrics read.
            device: The device the signature kernels are solved on.

        Returns:
            FamilyMetrics: The family's metrics, ready to compute.
        """
        del task, device  # A family that reads no fitted state and solves no kernel ignores both.
        return cls()

    @abc.abstractmethod
    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        """Compute the family's metrics for a batch of forecast pairs.

        Args:
            pairs: The forecast pairs to score, at least one.

        Returns:
            list[tuple[float, ...]]: The value of each metric on each pair, in the order of
            `metrics`, in input order.
        """
