import dataclasses
from collections.abc import Mapping, Sequence
from typing import Self

import torch

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._metrics import metrics as metrics_lib
from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._model import forecast as forecast_lib
from pseval._task import task as task_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """Every metric of a model's samples for one prefix.

    Attributes:
        prefix_ref: The prefix the scored samples continue.
        values: The value of each metric, by metric name.
    """

    prefix_ref: log_lib.PrefixRef
    values: dict[str, float]


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """Scores forecasts for prefixes of one split on every metric.

    It holds everything scoring reads and scores in its caller's process.

    Attributes:
        metrics: The metrics, reading the state fitted on the task's train split.
        traces: The activities and inter-event minutes of each case of the split, by case id,
            as the suffix of its empty prefix.
    """

    metrics: metrics_lib.Metrics
    traces: Mapping[case_lib.CaseId, case_lib.Suffix]

    @classmethod
    def of(cls, task: task_lib.Task, log: log_lib.Log, device: torch.device) -> Self:
        """Build the scorer of a task's split.

        Args:
            task: The task whose fitted state scores.
            log: The split of `task` the scored prefixes are taken from.
            device: The device the signature kernels are solved on.

        Returns:
            Scorer: The scorer of prefixes of `log`.
        """
        return cls(
            metrics=metrics_lib.Metrics.of(task=task, device=device),
            traces={case.case_id: case.suffix(0) for case in log.cases},
        )

    def score(self, forecasts: Sequence[forecast_lib.Forecast]) -> list[Score]:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
        were sampled.

        Args:
            forecasts: The forecasts to score, at least one, for prefixes of the scorer's split.

        Returns:
            list[Score]: The score of each forecast, in input order.
        """
        values = self.metrics.compute([self._scored_prefix(forecast) for forecast in forecasts])
        return [
            Score(prefix_ref=forecast.prefix_ref, values=prefix_values)
            for forecast, prefix_values in zip(forecasts, values, strict=True)
        ]

    def _scored_prefix(self, forecast: forecast_lib.Forecast) -> scored_prefix_lib.ScoredPrefix:
        """Join a forecast with its prefix's activities and the suffix its case observed."""
        trace = self.traces[forecast.prefix_ref.case_id]
        length = forecast.prefix_ref.length
        return scored_prefix_lib.ScoredPrefix(
            forecast=forecast,
            prefix_activities=trace.activities[:length],
            observed=case_lib.Suffix(
                activities=trace.activities[length:],
                inter_event_minutes=trace.inter_event_minutes[length:],
            ),
        )
