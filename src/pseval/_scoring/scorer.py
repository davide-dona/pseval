import dataclasses
from collections.abc import Mapping, Sequence
from typing import Self

import torch

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._task import task as task_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _pair as pair_lib
from pseval.metrics import _registry as registry


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """Every metric of a model's samples for one prefix.

    Attributes:
        prefix_ref: The prefix the scored samples continue.
        values: The value of each metric, by metric name, in `pseval.metrics.metric_names()`
            order.
    """

    prefix_ref: log_lib.PrefixRef
    values: dict[str, float]


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """Scores forecasts for prefixes of one split on every metric.

    It holds everything scoring reads and scores in its caller's process.

    Attributes:
        families: The metrics of each family, built from the task's fitted state, in column order.
        traces: The activities and inter-event minutes of each case of the split, by case id,
            as the suffix of its empty prefix.
    """

    families: tuple[metrics_base.FamilyMetrics, ...]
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
            families=registry.build_families(task=task, device=device),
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
        pairs = [self._pair(forecast) for forecast in forecasts]
        values: list[dict[str, float]] = [{} for _ in pairs]
        for family in self.families:
            names = [metric.name for metric in family.metrics]
            for pair_values, family_values in zip(values, family.values(pairs), strict=True):
                pair_values.update(zip(names, map(float, family_values), strict=True))
        return [
            Score(prefix_ref=forecast.prefix_ref, values=pair_values)
            for forecast, pair_values in zip(forecasts, values, strict=True)
        ]

    def _pair(self, forecast: forecast_lib.Forecast) -> pair_lib.ForecastPair:
        """Pair a forecast with the prefix and the observed suffix of its case."""
        trace = self.traces[forecast.prefix_ref.case_id]
        length = forecast.prefix_ref.length
        return pair_lib.ForecastPair(
            forecast=forecast,
            prefix=trace.activities[:length],
            observed=case_lib.Suffix(
                activities=trace.activities[length:],
                inter_event_minutes=trace.inter_event_minutes[length:],
            ),
        )
