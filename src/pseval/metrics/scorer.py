import dataclasses
import functools
import json
import pathlib
from collections.abc import Sequence
from typing import Self

import declarray
import numpy as np
import pandas as pd

from pseval import contract as contract_lib
from pseval import data
from pseval.metrics import catalog, signature
from pseval.metrics import inputs as inputs_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """The scoring state fitted on a benchmark's train split, and the scoring it drives.

    Attributes:
        contract: The benchmark's contract, whose vocabulary names the kernel axes and `UNK`.
        hard: The Declare model mined on train at the spec's thresholds, on activity names, whose
            rules full conformance checks.
        soft: Every Declare rule witnessed in some train trace, whose non-vacuous satisfaction the
            support score forecasts.
        kernel: The signature kernel calibrated on train.
    """

    contract: contract_lib.Contract
    hard: declarray.DeclareModel
    soft: declarray.DeclareModel
    kernel: signature.SignatureKernel

    @classmethod
    def fit(
        cls,
        train: data.Log,
        contract: contract_lib.Contract,
        *,
        declare_hard_min_support: float,
        declare_hard_min_confidence: float,
        declare_max_cardinality: int,
    ) -> Self:
        """Mine both Declare models and calibrate the signature kernel.

        Args:
            train: The train split.
            contract: The contract fitted on the same split.
            declare_hard_min_support: Least non-vacuous support a hard constraint reaches.
            declare_hard_min_confidence: Least confidence a hard constraint reaches.
            declare_max_cardinality: Largest occurrence count of the cardinality templates of
                both models.

        Returns:
            Scorer: The fitted scorer.
        """
        events = train.events()
        activities = events[data.ACTIVITY_KEY].astype(str)
        traces = activities.groupby(events[data.CASE_KEY], sort=False).agg(list).tolist()
        hard = declarray.mine(
            traces,
            min_support=declare_hard_min_support,
            min_confidence=declare_hard_min_confidence,
            max_cardinality=declare_max_cardinality,
        )
        return cls(
            contract=contract,
            hard=hard,
            soft=_mine_soft(traces, max_cardinality=declare_max_cardinality),
            kernel=_fit_kernel(train, alphabet=len(contract.vocabulary)),
        )

    def save(self, *, path: pathlib.Path, hard: pathlib.Path, soft: pathlib.Path) -> None:
        """Write the fitted scorer as a benchmark stores it, its contract aside.

        Args:
            path: Destination of the kernel calibration.
            hard: Destination of the hard Declare model, on activity names.
            soft: Destination of the soft Declare model, on activity names.
        """
        self.hard.save(hard)
        self.soft.save(soft)
        payload = {'signature_kernel': self.kernel.as_dict()}
        path.write_text(json.dumps(payload, indent=4) + '\n')

    @classmethod
    def load(
        cls,
        contract: contract_lib.Contract,
        *,
        path: pathlib.Path,
        hard: pathlib.Path,
        soft: pathlib.Path,
    ) -> Self:
        """Read a fitted scorer written by `save`.

        Args:
            contract: The benchmark's contract.
            path: The kernel calibration.
            hard: The hard Declare model.
            soft: The soft Declare model.

        Returns:
            Scorer: The stored scorer.
        """
        payload = json.loads(path.read_bytes())
        return cls(
            contract=contract,
            hard=declarray.DeclareModel.load(hard),
            soft=declarray.DeclareModel.load(soft),
            kernel=signature.SignatureKernel.from_dict(payload['signature_kernel']),
        )

    @functools.cached_property
    def hard_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the hard Declare model."""
        return declarray.Checker(self.hard)

    @functools.cached_property
    def soft_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the soft Declare model."""
        return declarray.Checker(self.soft)

    def score(self, log: data.Log, forecasts: Sequence[data.Forecast]) -> pd.DataFrame:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must honor the contract, which `Contract.require_forecasts` checked once
        when they were sampled. Observed activities outside the vocabulary, unseen in train, are
        scored as `UNK`.

        Args:
            log: The split the prefixes were taken from.
            forecasts: The forecasts to score.

        Returns:
            pd.DataFrame: One row per forecast in input order, one float64 column per
            `METRIC_NAMES` entry.
        """
        batch = inputs_lib.MetricInputs.of_batch(
            [self._pairing(log=log, forecast=forecast) for forecast in forecasts],
            hard_checker=self.hard_checker,
            soft_checker=self.soft_checker,
            kernel=self.kernel,
            axes=self.contract.axes,
        )
        return pd.DataFrame(
            [catalog.score_prefix(inputs) for inputs in batch],
            columns=list(catalog.METRIC_NAMES),
            dtype=np.float64,
        )

    def _pairing(self, log: data.Log, forecast: data.Forecast) -> inputs_lib.Pairing:
        """Join one forecast with its prefix's activities and observed suffix from `log`."""
        observed = log.suffix(forecast.prefix)
        return inputs_lib.Pairing(
            prefix_activities=self.contract.known(log.prefix_activities(forecast.prefix)),
            forecast=forecast,
            observed=data.Suffix(
                activities=self.contract.known(observed.activities),
                inter_event_minutes=observed.inter_event_minutes,
            ),
        )


def _mine_soft(traces: list[list[str]], *, max_cardinality: int) -> declarray.DeclareModel:
    """Mine every rule some train trace witnesses, at confidence 0.

    A support of one trace in the split keeps exactly the witnessed rules, whose non-vacuous
    satisfaction the support score forecasts.
    """
    return declarray.mine(
        traces,
        min_support=1.0 / len(traces),
        min_confidence=0.0,
        max_cardinality=max_cardinality,
    )


def _fit_kernel(train: data.Log, *, alphabet: int) -> signature.SignatureKernel:
    """Calibrate the signature kernel on the longest suffix of every training case.

    A case's longest suffix follows its first event, since every prefix holds at least one event,
    so its inter-event times are all measured from a real preceding event.
    """
    suffixes = [
        train.suffix(data.Prefix(case_id=case_id, length=1)) for case_id in train.case_ids()
    ]
    return signature.SignatureKernel.fit(
        [suffix.inter_event_minutes for suffix in suffixes], alphabet=alphabet
    )
