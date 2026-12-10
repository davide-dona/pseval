import dataclasses
from collections.abc import Mapping, Sequence
from typing import Self

import torch

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._task import task as task_lib
from pseval.metrics import _evaluator as evaluator_lib
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _score as score_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """Scores forecasts for prefixes of one split against their observed suffixes.

    It holds everything scoring reads, so a worker process receives it once.

    Attributes:
        evaluator: Computes every metric from the task's fitted state.
        cases: The cases of the split, by case id, without their case and event attributes.
    """

    evaluator: evaluator_lib.Evaluator
    cases: Mapping[case_lib.CaseId, case_lib.Case]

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
            evaluator=evaluator_lib.Evaluator.of(task=task, device=device),
            cases={case.case_id: _without_attributes(case) for case in log.cases},
        )

    def score(self, forecasts: Sequence[forecast_lib.Forecast]) -> list[score_lib.Score]:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
        were sampled.

        Args:
            forecasts: The forecasts to score, at least one, for prefixes of the scorer's split.

        Returns:
            list[score_lib.Score]: The score of each forecast, in input order.
        """
        return self.evaluator.score(
            [
                pairing_lib.Pairing(case=self.cases[forecast.prefix_ref.case_id], forecast=forecast)
                for forecast in forecasts
            ]
        )


def _without_attributes(case: case_lib.Case) -> case_lib.Case:
    """The case without its case and event attributes, which no metric reads, so each worker
    receives a light copy."""
    return case_lib.Case(
        case_id=case.case_id,
        timestamps=case.timestamps,
        activities=case.activities,
        resources=case.resources,
        attributes={},
        event_attributes={},
    )
