import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
import torch

from pseval import _artifact as artifact
from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._task import task as task_lib
from pseval._task.fitted import declare as declare_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._signature import kernel as kernel_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """Scores forecasts for prefixes of one split against their observed suffixes.

    It holds everything scoring reads, so a worker process receives it once.

    Attributes:
        declare: The task's Declare model, which full conformance checks. A process that
            receives it before its checker is built builds its own on first use.
        signature_kernel: The task's signature kernel, which scores activities unseen in train,
            observed or sampled, as the one activity `UNK`.
        log: The split the prefixes are taken from, its events reduced to their activities and
            inter-event minutes.
    """

    declare: declare_lib.DeclareModel
    signature_kernel: kernel_lib.SignatureKernel
    log: log_lib.Log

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
            declare=task_lib.declare_model(task),
            signature_kernel=kernel_lib.SignatureKernel(
                vocabulary=task.vocabulary, time_scale=task_lib.time_scale(task)
            ),
            log=_scored_columns(log),
        )

    def score(
        self, forecasts: Sequence[forecast_lib.Forecast], *, device: torch.device
    ) -> pd.DataFrame:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
        were sampled.

        Args:
            forecasts: The forecasts to score, at least one, for prefixes of the scorer's split.
            device: The device the signature kernels are solved on.

        Returns:
            pd.DataFrame: One scores row per forecast in input order: the `artifact.PREFIX_FIELDS`
            columns, the int64 `suffix_length` of the observed suffix, then one float64 column per
            metric, in `metrics_base.metric_names()` order.
        """
        pairings = [
            pairing_lib.Pairing(
                prefix=self.log.prefix(forecast.prefix_ref),
                forecast=forecast,
                observed=self.log.suffix(forecast.prefix_ref),
            )
            for forecast in forecasts
        ]
        batch = inputs_lib.MetricInputs.of_batch(
            pairings,
            declare_checker=self.declare.checker,
            signature_kernel=self.signature_kernel,
            device=device,
        )
        rows = [
            artifact.prefix_fields(inputs.pairing.forecast.prefix_ref)
            | {'suffix_length': len(inputs.pairing.observed)}
            | metrics_base.compute(inputs)
            for inputs in batch
        ]
        return pd.DataFrame(rows).astype(dict.fromkeys(metrics_base.metric_names(), np.float64))


def _scored_columns(log: log_lib.Log) -> log_lib.Log:
    """The log reduced to the event columns scoring reads, so each worker receives a light copy."""
    return log_lib.Log(
        cases=[
            case_lib.Case(
                case_id=case.case_id,
                case_start=case.case_start,
                activities=case.activities,
                resources=case.resources,
                inter_event_minutes=case.inter_event_minutes,
                attributes={},
                event_attributes={},
            )
            for case in log.cases
        ],
        scored_prefix_lengths=log.scored_prefix_lengths,
    )
