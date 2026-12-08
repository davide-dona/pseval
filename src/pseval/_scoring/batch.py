import dataclasses
from collections.abc import Mapping, Sequence
from typing import Self

import pyarrow as pa
import torch

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._scoring import store as scoring_store
from pseval._task import task as task_lib
from pseval.metrics import _evaluator as evaluator_lib
from pseval.metrics import _pairing as pairing_lib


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
    def of(cls, task: task_lib.Task, log: log_lib.Log) -> Self:
        """Build the scorer of a task's split.

        Args:
            task: The task whose fitted state scores.
            log: The split of `task` the scored prefixes are taken from.

        Returns:
            Scorer: The scorer of prefixes of `log`.
        """
        return cls(
            evaluator=evaluator_lib.Evaluator.of(task),
            cases={case.case_id: _without_attributes(case) for case in log.cases},
        )

    def score(
        self, forecasts: Sequence[forecast_lib.Forecast], *, device: torch.device
    ) -> pa.Table:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
        were sampled.

        Args:
            forecasts: The forecasts to score, at least one, for prefixes of the scorer's split.
            device: The device the signature kernels are solved on.

        Returns:
            pa.Table: One scores file row per forecast, in input order.
        """
        pairings = [
            pairing_lib.Pairing(case=self.cases[forecast.prefix_ref.case_id], forecast=forecast)
            for forecast in forecasts
        ]
        return pa.table(
            {
                'case_id': [pairing.prefix_ref.case_id for pairing in pairings],
                'prefix_length': [pairing.prefix_ref.length for pairing in pairings],
                'suffix_length': [len(pairing.observed) for pairing in pairings],
                **self.evaluator.compute(pairings=pairings, device=device),
            },
            schema=scoring_store.SCHEMA,
        )


def _without_attributes(case: case_lib.Case) -> case_lib.Case:
    """The case without its case and event attributes, which no metric reads, so each worker
    receives a light copy."""
    return case_lib.Case(
        case_id=case.case_id,
        case_start=case.case_start,
        activities=case.activities,
        resources=case.resources,
        inter_event_minutes=case.inter_event_minutes,
        attributes={},
        event_attributes={},
    )
