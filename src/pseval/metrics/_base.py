import abc
import dataclasses
import enum
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Self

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
class Metric[V]:
    """One metric, computed for one prefix from the view its family builds of the prefix.

    Attributes:
        name: The metric's name, its column in the scores file.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
        compute: The metric's value for one prefix, from that prefix's view.
    """

    name: str
    proper: bool
    compute: Callable[[V], float]


class FamilyMetrics[V](abc.ABC):
    """Computes the metrics of one family for a batch of pairings.

    The family builds one view per pairing for the whole batch at once, such as the signature
    kernels or the Declare checks, and each metric then reads only its pairing's view.

    Attributes:
        family: The family the metrics are grouped in.
        metrics: The family's metrics, in scores file column order.
    """

    family: ClassVar[Family]
    metrics: ClassVar[tuple[Metric[Any], ...]]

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
    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[V]:
        """Build the view every metric of the family reads, for each pairing of a batch.

        Args:
            pairings: The pairings to score, at least one.

        Returns:
            list[V]: The view of each pairing, in input order.
        """

    def values(self, pairings: Sequence[pairing_lib.Pairing]) -> list[dict[str, float]]:
        """Compute the family's metrics for a batch of pairings.

        Args:
            pairings: The pairings to score, at least one.

        Returns:
            list[dict[str, float]]: The value of each metric on each pairing, by metric name in
            the order of `metrics`, in input order.
        """
        return [
            {metric.name: float(metric.compute(view)) for metric in self.metrics}
            for view in self.views(pairings)
        ]
