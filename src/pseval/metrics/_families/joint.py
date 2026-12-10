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
class JointMetrics(metrics_base.FamilyMetrics[gram.Kernels]):
    """Scores the activities and times of the samples together, under the signature kernel.

    Attributes:
        kernel: The signature kernel of activities and times.
        device: The device the kernels are solved on.
    """

    family = metrics_base.Family.JOINT
    metrics = (
        metrics_base.Metric(
            name='signature_kernel_score', proper=True, compute=kernel_view.kernel_score
        ),
    )

    kernel: kernel_lib.JointKernel
    device: torch.device

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        return cls(
            kernel=kernel_lib.JointKernel(
                vocabulary=task.vocabulary, time_scale=task_lib.time_scale(task)
            ),
            device=device,
        )

    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[gram.Kernels]:
        return self.kernel.kernels(pairings=pairings, device=self.device)
