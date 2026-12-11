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
class ActivityMetrics(metrics_base.FamilyMetrics):
    """Scores the order of the samples' activities, ignoring time, under the signature kernel:
    its fair kernel score and the score's spread term.

    Attributes:
        kernel: The signature kernel of activities alone.
        device: The device the kernels are solved on.
    """

    metrics = (
        metrics_base.Metric(name='activity_kernel_score', proper=True),
        metrics_base.Metric(name='activity_kernel_spread', proper=False),
    )

    kernel: kernel_lib.ActivityKernel
    device: torch.device

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        return cls(kernel=kernel_lib.ActivityKernel(vocabulary=task.vocabulary), device=device)

    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        return [
            (
                scoring_rules.kernel_score(kernels.between_samples, kernels.to_observed),
                scoring_rules.kernel_spread(kernels.between_samples),
            )
            for kernels in self.kernel.kernels(pairs=pairs, device=self.device)
        ]
