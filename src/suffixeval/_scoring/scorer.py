import dataclasses
from collections.abc import Mapping, Sequence
from typing import Self

from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib
from suffixeval._metrics import metric_set
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._model import answers as answers_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """Every metric of a model's answer for one prefix.

    Attributes:
        prefix_ref: The prefix the scored answer continues.
        values: The value of each metric, by metric name.
    """

    prefix_ref: log_lib.PrefixRef
    values: dict[str, float]


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer[A: answers_lib.Answer]:
    """Scores answers for prefixes of one split on every metric of a setting.

    It holds everything scoring reads and scores in its caller's process.

    Attributes:
        metrics: The metrics, reading the state fitted on the task's train split.
        traces: The activities and inter-event minutes of each case of the split, by case id,
            as the suffix of its empty prefix.
    """

    metrics: metric_set.MetricSet[A]
    traces: Mapping[case_lib.CaseId, case_lib.Suffix]

    @classmethod
    def of(cls, metrics: metric_set.MetricSet[A], log: log_lib.Log) -> Self:
        """Build the scorer of a split.

        Args:
            metrics: The metrics to compute.
            log: The split the scored prefixes are taken from.

        Returns:
            Scorer: The scorer of prefixes of `log`.
        """
        return cls(metrics=metrics, traces={case.case_id: case.suffix(0) for case in log.cases})

    def score(self, answers: Sequence[A]) -> list[Score]:
        """Score a batch of answers against the observed suffixes of their prefixes.

        The answers must have passed the checks of `_model.answers.answer_batches` when the model
        gave them.

        Args:
            answers: The answers to score, at least one, for prefixes of the scorer's split.

        Returns:
            list[Score]: The score of each answer, in input order.
        """
        values = self.metrics.compute([self._scored_prefix(answer) for answer in answers])
        return [
            Score(prefix_ref=answer.prefix_ref, values=prefix_values)
            for answer, prefix_values in zip(answers, values, strict=True)
        ]

    def _scored_prefix(self, answer: A) -> scored_prefix_lib.ScoredPrefix[A]:
        """Join an answer with its prefix's activities and the suffix its case observed."""
        trace = self.traces[answer.prefix_ref.case_id]
        length = answer.prefix_ref.length
        return scored_prefix_lib.ScoredPrefix(
            answer=answer,
            prefix_activities=trace.activities[:length],
            observed=case_lib.Suffix(
                activities=trace.activities[length:],
                inter_event_minutes=trace.inter_event_minutes[length:],
            ),
        )
