import dataclasses
from collections.abc import Collection, Sequence
from typing import Self

import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _score as score_lib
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
    """Scores batches of pairings on every metric, from the state a task fitted on train.

    Attributes:
        families: The metrics of each family, in column order.
    """

    families: tuple[metrics_base.FamilyMetrics, ...]

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        """Build the evaluator of a task.

        Args:
            task: The task whose fitted state the metrics read.
            device: The device the signature kernels are solved on.

        Returns:
            Evaluator: Every family's metrics.
        """
        return cls(
            families=tuple(
                family_metrics.of(task=task, device=device) for family_metrics in FAMILIES
            )
        )

    def score(self, pairings: Sequence[pairing_lib.Pairing]) -> list[score_lib.Score]:
        """Score a batch of pairings on every metric.

        Args:
            pairings: The pairings to score, at least one.

        Returns:
            list[score_lib.Score]: The score of each pairing, in input order.
        """
        values: list[dict[str, float]] = [{} for _ in pairings]
        for family_metrics in self.families:
            for pairing_values, family_values in zip(
                values, family_metrics.values(pairings), strict=True
            ):
                pairing_values |= family_values
        return [
            score_lib.Score(prefix_ref=pairing.prefix_ref, values=pairing_values)
            for pairing, pairing_values in zip(pairings, values, strict=True)
        ]
