import dataclasses
from collections.abc import Sequence
from typing import Self

import torch

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task import task as task_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.groups import (
    activity,
    conformance,
    joint,
    legacy,
    remaining_time,
    suffix_length,
)

# Every metric, `group/metric`, in the column order of the scores file.
NAMES = (
    *joint.NAMES,
    *activity.NAMES,
    *suffix_length.NAMES,
    *remaining_time.NAMES,
    *conformance.NAMES,
    *legacy.NAMES,
)


@dataclasses.dataclass(frozen=True)
class Metrics:
    """Computes every probabilistic metric of a task, reading its state fitted on train.

    It holds plain values only, so it is copied to each scoring process.

    Attributes:
        vocabulary: The task's vocabulary, one signature path axis per entry, which also codes
            the activities the distance kernels compare.
        time_scale: Factor on each `log1p` of an inter-event time in minutes in the joint
            signature path.
        declare: The task's Declare model. A process that receives it before its checker is built
            builds its own on first use.
        device: The device the signature kernels are solved on.
    """

    vocabulary: vocabulary_lib.Vocabulary
    time_scale: float
    declare: declare_lib.DeclareModel
    device: torch.device

    @classmethod
    def of(cls, task: task_lib.Task, device: torch.device) -> Self:
        """Gather the metrics of a task.

        Args:
            task: The task whose state fitted on train the metrics read.
            device: The device the signature kernels are solved on.

        Returns:
            Metrics: The metrics of `task`.
        """
        return cls(
            vocabulary=task.vocabulary,
            time_scale=task_lib.time_scale(task),
            declare=task_lib.declare_model(task),
            device=device,
        )

    @property
    def names(self) -> tuple[str, ...]:
        """The name of each metric, in the column order of the scores file."""
        return NAMES

    def compute(
        self, scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]]
    ) -> list[dict[str, float]]:
        """Compute every metric for a batch of scored prefixes, batched work once for the batch.

        Args:
            scored_prefixes: The scored prefixes, at least one.

        Returns:
            list[dict[str, float]]: The value of each metric on each prefix, by name, in `NAMES`
            order, prefixes in input order.
        """
        groups = (
            joint.values(
                scored_prefixes,
                vocabulary=self.vocabulary,
                time_scale=self.time_scale,
                device=self.device,
            ),
            activity.values(scored_prefixes, vocabulary=self.vocabulary, device=self.device),
            suffix_length.values(scored_prefixes),
            remaining_time.values(scored_prefixes),
            conformance.values(scored_prefixes, declare=self.declare),
            legacy.values(scored_prefixes, vocabulary=self.vocabulary),
        )
        # Each group gives one row per prefix; a prefix's rows merge in `NAMES` order.
        return [
            {name: value for row in rows for name, value in row.items()}
            for rows in zip(*groups, strict=True)
        ]
