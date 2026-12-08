import dataclasses
from collections.abc import Collection, Sequence
from typing import Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._families import activity, conformance, joint, remaining_time, suffix_length

# Every family, in scores file column order.
FAMILIES: tuple[type[metrics_base.FamilyMetrics], ...] = (
    joint.JointMetrics,
    activity.ActivityMetrics,
    suffix_length.SuffixLengthMetrics,
    remaining_time.RemainingTimeMetrics,
    conformance.ConformanceMetrics,
)


def metric_names(
    *, families: Collection[metrics_base.Family] | None = None, proper: bool | None = None
) -> list[str]:
    """Name the metrics that pass every given filter.

    Args:
        families: Keep only metrics of these families. `None` keeps every family.
        proper: Keep only proper metrics if true, only diagnostics if false. `None` keeps both.

    Returns:
        list[str]: The selected metric names, the scores file columns, in column order.
    """
    return [
        metric.name
        for family_metrics in FAMILIES
        if families is None or family_metrics.family in families
        for metric in family_metrics.metrics
        if proper is None or metric.proper == proper
    ]


@dataclasses.dataclass(frozen=True, eq=False)
class Evaluator:
    """Computes every metric for batches of pairings, from the state a task fitted on train.

    Attributes:
        families: The metrics of each family, in column order.
    """

    families: tuple[metrics_base.FamilyMetrics, ...]

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        """Build the evaluator of a task.

        Args:
            task: The task whose fitted state the metrics read.

        Returns:
            Evaluator: Every family's metrics.
        """
        return cls(families=tuple(family_metrics.of(task) for family_metrics in FAMILIES))

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        """Compute every metric for a batch of pairings.

        Args:
            pairings: The pairings to score, at least one.
            device: The device the signature kernels are solved on.

        Returns:
            dict[str, np.ndarray]: `[B]` float64 value of each metric on each pairing, by metric
            name, in `metric_names()` order.
        """
        columns: dict[str, np.ndarray] = {}
        for family_metrics in self.families:
            family_columns = family_metrics.compute(pairings=pairings, device=device)
            names = [metric.name for metric in family_metrics.metrics]
            if list(family_columns) != names:
                raise RuntimeError(
                    f'{type(family_metrics).__name__} computes {list(family_columns)}'
                )
            columns |= family_columns
        return columns
