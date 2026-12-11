import dataclasses
from collections.abc import Sequence
from typing import Self

import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pair as pair_lib
from pseval.metrics import _scoring_rules as scoring_rules
from pseval.metrics._signature import kernel as kernel_lib


@dataclasses.dataclass(frozen=True)
class JointMetrics(metrics_base.FamilyMetrics):
    """Scores the activities and times of the samples together, under the signature kernel.

    Attributes:
        kernel: The signature kernel of activities and times.
        device: The device the kernels are solved on.
    """

    metrics = (metrics_base.Metric(name='signature_kernel_score', proper=True),)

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

    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        return [
            (scoring_rules.kernel_score(kernels.between_samples, kernels.to_observed),)
            for kernels in self.kernel.kernels(pairs=pairs, device=self.device)
        ]
