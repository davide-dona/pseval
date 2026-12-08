import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval._task.fitted import declare as declare_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib


@dataclasses.dataclass(frozen=True)
class ConformanceMetrics(metrics_base.FamilyMetrics):
    """Checks whether the prefix, completed by each sample and by the observed suffix, satisfies
    the Declare model mined on train: the fraction of samples whose completed trace does, and
    whether the observed completed trace does.

    Traces are checked by activity name, since an activity the model does not mention matches no
    constraint whatever its name.

    Attributes:
        declare: The task's Declare model. A process that receives it before its checker is built
            builds its own on first use.
    """

    family = metrics_base.Family.CONFORMANCE
    metrics = (
        metrics_base.Metric(name='full_conformance_sample_rate'),
        metrics_base.Metric(name='full_conformance_observed'),
    )

    declare: declare_lib.DeclareModel

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        return cls(declare=task_lib.declare_model(task))

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        del device  # Nothing here is solved on a device.
        # Each pairing's samples, then its observed suffix, each completing its prefix, in one
        # batched check.
        full = self.declare.checker.check(
            [
                np.concatenate([pairing.prefix_activities, suffix.activities])
                for pairing in pairings
                for suffix in (*pairing.forecast, pairing.observed)
            ]
        ).full
        traces_per_pairing = [len(pairing.forecast) + 1 for pairing in pairings]
        per_pairing = np.split(
            np.asarray(full, dtype=np.float64), np.cumsum(traces_per_pairing)[:-1]
        )
        return {
            'full_conformance_sample_rate': np.array(
                [checks[:-1].mean() for checks in per_pairing]
            ),
            'full_conformance_observed': np.array([checks[-1] for checks in per_pairing]),
        }
