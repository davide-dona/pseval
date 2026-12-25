import dataclasses
from collections.abc import Sequence
from typing import Self

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task import task as task_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.point import _prediction as prediction_lib
from suffixeval.point._metrics.groups import (
    activity,
    conformance,
    remaining_time,
    suffix_length,
)

# Every metric, `group/metric`, in the column order of the scores file.
NAMES = (
    *activity.NAMES,
    *suffix_length.NAMES,
    *remaining_time.NAMES,
    *conformance.NAMES,
)


@dataclasses.dataclass(frozen=True)
class Metrics:
    """Computes every point metric of a task, reading its state fitted on train.

    Attributes:
        vocabulary: The task's vocabulary, which codes the activities compared.
        declare: The task's Declare model.
    """

    vocabulary: vocabulary_lib.Vocabulary
    declare: declare_lib.DeclareModel

    @classmethod
    def of(cls, task: task_lib.Task) -> Self:
        """Gather the metrics of a task.

        Args:
            task: The task whose state fitted on train the metrics read.

        Returns:
            Metrics: The metrics of `task`.
        """
        return cls(vocabulary=task.vocabulary, declare=task_lib.declare_model(task))

    @property
    def names(self) -> tuple[str, ...]:
        """The name of each metric, in the column order of the scores file."""
        return NAMES

    def compute(
        self, scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[prediction_lib.Prediction]]
    ) -> list[dict[str, float]]:
        """Compute every metric for a batch of scored prefixes, batched work once for the batch.

        Args:
            scored_prefixes: The scored prefixes, at least one.

        Returns:
            list[dict[str, float]]: The value of each metric on each prefix, by name, in `NAMES`
            order, prefixes in input order.
        """
        groups = (
            activity.values(scored_prefixes, vocabulary=self.vocabulary),
            suffix_length.values(scored_prefixes),
            remaining_time.values(scored_prefixes),
            conformance.values(scored_prefixes, declare=self.declare),
        )
        # Each group gives one row per prefix; a prefix's rows merge in `NAMES` order.
        return [
            {name: value for row in rows for name, value in row.items()}
            for rows in zip(*groups, strict=True)
        ]
