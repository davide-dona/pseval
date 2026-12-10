import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval._task.fitted import declare as declare_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib


@dataclasses.dataclass(frozen=True, eq=False)
class ConformanceView:
    """Whether a prefix, completed by each sample and by its observed suffix, satisfies the
    Declare model.

    Attributes:
        samples: `[K]` bool whether the prefix completed by each sample satisfies the model.
        observed: Whether the prefix completed by the observed suffix satisfies the model.
    """

    samples: np.ndarray
    observed: bool


@dataclasses.dataclass(frozen=True)
class ConformanceMetrics(metrics_base.FamilyMetrics[ConformanceView]):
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
        metrics_base.Metric(
            name='full_conformance_sample_rate',
            proper=False,
            compute=lambda view: view.samples.mean(),
        ),
        metrics_base.Metric(
            name='full_conformance_observed', proper=False, compute=lambda view: view.observed
        ),
    )

    declare: declare_lib.DeclareModel

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        del device  # Nothing here is solved on a device.
        return cls(declare=task_lib.declare_model(task))

    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[ConformanceView]:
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
        per_pairing = np.split(np.asarray(full, dtype=bool), np.cumsum(traces_per_pairing)[:-1])
        return [
            ConformanceView(samples=checks[:-1], observed=bool(checks[-1]))
            for checks in per_pairing
        ]
