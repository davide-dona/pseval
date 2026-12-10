import dataclasses
from collections.abc import Sequence
from typing import Self

import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._families import kernel_view
from pseval.metrics._signature import gram
from pseval.metrics._signature import kernel as kernel_lib


@dataclasses.dataclass(frozen=True)
class ActivityMetrics(metrics_base.FamilyMetrics[gram.Kernels]):
    """Scores the order of the samples' activities, ignoring time, under the signature kernel:
    its fair kernel score and the score's spread term.

    Attributes:
        kernel: The signature kernel of activities alone.
        device: The device the kernels are solved on.
    """

    family = metrics_base.Family.ACTIVITY
    metrics = (
        metrics_base.Metric(
            name='activity_kernel_score', proper=True, compute=kernel_view.kernel_score
        ),
        metrics_base.Metric(
            name='activity_kernel_spread', proper=False, compute=kernel_view.kernel_spread
        ),
    )

    kernel: kernel_lib.ActivityKernel
    device: torch.device

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        return cls(kernel=kernel_lib.ActivityKernel(vocabulary=task.vocabulary), device=device)

    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[gram.Kernels]:
        return self.kernel.kernels(pairings=pairings, device=self.device)
