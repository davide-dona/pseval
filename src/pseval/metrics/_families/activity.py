import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _scoring_rules as scoring_rules
from pseval.metrics._signature import kernel as kernel_lib


@dataclasses.dataclass(frozen=True)
class ActivityMetrics(metrics_base.FamilyMetrics):
    """Scores the order of the samples' activities, ignoring time, under the signature kernel:
    its fair kernel score and the score's spread term.

    Attributes:
        kernel: The signature kernel of activities alone.
    """

    family = metrics_base.Family.ACTIVITY
    metrics = (
        metrics_base.Metric(name='activity_kernel_score', proper=True),
        metrics_base.Metric(name='activity_kernel_spread'),
    )

    kernel: kernel_lib.ActivityKernel

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        return cls(kernel=kernel_lib.ActivityKernel(vocabulary=task.vocabulary))

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        kernels = self.kernel.kernels(pairings=pairings, device=device)
        return {
            'activity_kernel_score': np.array(
                [
                    scoring_rules.kernel_score(
                        between_samples=kernel.between_samples, to_observed=kernel.to_observed
                    )
                    for kernel in kernels
                ]
            ),
            'activity_kernel_spread': np.array(
                [scoring_rules.kernel_spread(kernel.between_samples) for kernel in kernels]
            ),
        }
