import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch

from pseval._task import task as task_lib
from pseval._task.fitted import declare as declare_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pair as pair_lib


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

    metrics = (
        metrics_base.Metric(name='full_conformance_sample_rate', proper=False),
        metrics_base.Metric(name='full_conformance_observed', proper=False),
    )

    declare: declare_lib.DeclareModel

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        del device  # Nothing here is solved on a device.
        return cls(declare=task_lib.declare_model(task))

    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        # Each pair's samples, then its observed suffix, each completing its prefix, in one
        # batched check.
        full = self.declare.checker.check(
            [
                np.concatenate([pair.prefix, suffix.activities])
                for pair in pairs
                for suffix in (*pair.forecast, pair.observed)
            ]
        ).full
        traces_per_pair = [len(pair.forecast) + 1 for pair in pairs]
        per_pair = np.split(np.asarray(full, dtype=bool), np.cumsum(traces_per_pair)[:-1])
        return [(float(checks[:-1].mean()), float(checks[-1])) for checks in per_pair]
