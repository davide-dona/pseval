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
class JointMetrics(metrics_base.FamilyMetrics):
    """Scores the activities and times of the samples together, under the signature kernel.

    Attributes:
        kernel: The signature kernel of activities and times.
    """

    family = metrics_base.Family.JOINT
    metrics = (metrics_base.Metric(name='signature_kernel_score', proper=True),)

    kernel: kernel_lib.JointKernel

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        return cls(
            kernel=kernel_lib.JointKernel(
                vocabulary=task.vocabulary, time_scale=task_lib.time_scale(task)
            )
        )

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        kernels = self.kernel.kernels(pairings=pairings, device=device)
        return {
            'signature_kernel_score': np.array(
                [
                    scoring_rules.kernel_score(
                        between_samples=kernel.between_samples, to_observed=kernel.to_observed
                    )
                    for kernel in kernels
                ]
            )
        }
