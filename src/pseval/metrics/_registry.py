from collections.abc import Collection

import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics._families import activity, conformance, joint, remaining_time, suffix_length

# The metrics of each family. Families are always read in `Family` order, the column order.
FAMILIES: dict[metrics_base.Family, type[metrics_base.FamilyMetrics]] = {
    metrics_base.Family.JOINT: joint.JointMetrics,
    metrics_base.Family.ACTIVITY: activity.ActivityMetrics,
    metrics_base.Family.SUFFIX_LENGTH: suffix_length.SuffixLengthMetrics,
    metrics_base.Family.REMAINING_TIME: remaining_time.RemainingTimeMetrics,
    metrics_base.Family.CONFORMANCE: conformance.ConformanceMetrics,
}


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
        for family in metrics_base.Family
        if families is None or family in families
        for metric in FAMILIES[family].metrics
        if proper is None or metric.proper == proper
    ]


def build_families(
    task: task_lib.Task, device: torch.device
) -> tuple[metrics_base.FamilyMetrics, ...]:
    """Build every family's metrics from the state a task fitted on train.

    Args:
        task: The task whose fitted state the metrics read.
        device: The device the signature kernels are solved on.

    Returns:
        tuple[metrics_base.FamilyMetrics, ...]: The metrics of each family, in column order.
    """
    return tuple(FAMILIES[family].of(task=task, device=device) for family in metrics_base.Family)
