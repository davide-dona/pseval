import dataclasses
import functools
import json
import pathlib
from collections.abc import Sequence
from typing import Self

import declarray
import numpy as np
import pandas as pd
import torch

from pseval import artifact
from pseval import log as log_lib
from pseval.metrics import catalog, signature, vocabulary
from pseval.metrics import inputs as inputs_lib
from pseval.model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """The scoring state fitted on a benchmark's train split, and the scoring it drives.

    Attributes:
        vocabulary: The train activities, which name the kernel axes, and `UNK`, which every
            other activity is scored as.
        hard: The Declare model mined on train at the protocol's thresholds, on activity names,
            whose rules full conformance checks.
        soft: Every Declare rule witnessed in some train trace, whose non-vacuous satisfaction the
            support score forecasts.
        kernel: The signature kernel calibrated on train.
    """

    vocabulary: vocabulary.Vocabulary
    hard: declarray.DeclareModel
    soft: declarray.DeclareModel
    kernel: signature.SignatureKernel

    @classmethod
    def fit(
        cls,
        train: log_lib.Log,
        *,
        declare_hard_min_support: float,
        declare_hard_min_confidence: float,
        declare_max_cardinality: int,
    ) -> Self:
        """Read the vocabulary, mine both Declare models, and calibrate the signature kernel.

        Args:
            train: The train split.
            declare_hard_min_support: Least non-vacuous support a hard constraint reaches.
            declare_hard_min_confidence: Least confidence a hard constraint reaches.
            declare_max_cardinality: Largest occurrence count of the cardinality templates of
                both models.

        Returns:
            Scorer: The fitted scorer.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        train_vocabulary = vocabulary.Vocabulary.fit(train)
        traces = [
            trace.tolist() for trace in np.split(train.activities(), train.case_offsets()[1:-1])
        ]
        hard = declarray.mine(
            traces,
            min_support=declare_hard_min_support,
            min_confidence=declare_hard_min_confidence,
            max_cardinality=declare_max_cardinality,
        )
        return cls(
            vocabulary=train_vocabulary,
            hard=hard,
            soft=_mine_soft(traces, max_cardinality=declare_max_cardinality),
            kernel=_fit_kernel(train, alphabet=len(train_vocabulary.names)),
        )

    def save(self, *, path: pathlib.Path, hard: pathlib.Path, soft: pathlib.Path) -> None:
        """Write the fitted scorer as a benchmark stores it.

        Args:
            path: Destination of the vocabulary and the kernel's time scale.
            hard: Destination of the hard Declare model, on activity names.
            soft: Destination of the soft Declare model, on activity names.
        """
        self.hard.save(hard)
        self.soft.save(soft)
        # The kernel's alphabet is not stored: it is the vocabulary size, one axis per entry.
        payload = {
            'vocabulary': list(self.vocabulary.names),
            'signature_kernel': {'time_scale': self.kernel.time_scale},
        }
        path.write_text(json.dumps(payload, indent=4) + '\n')

    @classmethod
    def load(cls, *, path: pathlib.Path, hard: pathlib.Path, soft: pathlib.Path) -> Self:
        """Read a fitted scorer written by `save`.

        Args:
            path: The vocabulary and the kernel's time scale.
            hard: The hard Declare model.
            soft: The soft Declare model.

        Returns:
            Scorer: The stored scorer.
        """
        payload = json.loads(path.read_bytes())
        names = tuple(payload['vocabulary'])
        return cls(
            vocabulary=vocabulary.Vocabulary(names=names),
            hard=declarray.DeclareModel.load(hard),
            soft=declarray.DeclareModel.load(soft),
            kernel=signature.SignatureKernel(
                time_scale=float(payload['signature_kernel']['time_scale']), alphabet=len(names)
            ),
        )

    @functools.cached_property
    def hard_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the hard Declare model."""
        return declarray.Checker(self.hard)

    @functools.cached_property
    def soft_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the soft Declare model."""
        return declarray.Checker(self.soft)

    def score(
        self,
        log: log_lib.Log,
        forecasts: Sequence[forecast_lib.Forecast],
        *,
        device: torch.device,
    ) -> pd.DataFrame:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `pseval.model.sampling.forecast_batches`
        when they were sampled. Activities outside the vocabulary, unseen in train, are scored as
        `UNK`, whether a prefix, an observed suffix, or a sample holds them.

        Args:
            log: The split the prefixes were taken from.
            forecasts: The forecasts to score.
            device: The device the signature kernels are solved on.

        Returns:
            pd.DataFrame: One scores row per forecast in input order: the `artifact.PREFIX_FIELDS`
            columns, the int64 `suffix_length` of the observed suffix, then one float64 column
            per `METRIC_NAMES` entry.
        """
        pairings = [self._pairing(log=log, forecast=forecast) for forecast in forecasts]
        batch = inputs_lib.MetricInputs.of_batch(
            pairings,
            hard_checker=self.hard_checker,
            soft_checker=self.soft_checker,
            kernel=self.kernel,
            alphabet=self.vocabulary.names,
            device=device,
        )
        keys = pd.DataFrame(
            artifact.encode_prefix_refs([pairing.prefix_ref for pairing in pairings])
            | {
                'suffix_length': np.fromiter(
                    (pairing.lengths[-1] for pairing in pairings), np.int64, len(pairings)
                )
            }
        )
        metrics = pd.DataFrame(
            [catalog.score_prefix(inputs) for inputs in batch],
            columns=list(catalog.METRIC_NAMES),
            dtype=np.float64,
        )
        return pd.concat([keys, metrics], axis=1)

    def _pairing(self, log: log_lib.Log, forecast: forecast_lib.Forecast) -> inputs_lib.Pairing:
        """Join one forecast with its prefix and observed suffix from `log`, all in codes."""
        prefix_activities = log.prefix_activities(forecast.prefix_ref)
        observed = log.suffix_activities(forecast.prefix_ref)
        # One lookup codes the prefix, the samples, and the observed suffix, in that order.
        codes = self.vocabulary.encode(
            np.concatenate([prefix_activities, forecast.activities, observed])
        )
        return inputs_lib.Pairing(
            prefix_ref=forecast.prefix_ref,
            prefix_codes=codes[: len(prefix_activities)],
            codes=codes[len(prefix_activities) :],
            inter_event_minutes=np.concatenate(
                [
                    forecast.inter_event_minutes,
                    log.suffix_inter_event_minutes(forecast.prefix_ref),
                ]
            ),
            offsets=np.append(forecast.offsets, forecast.offsets[-1] + len(observed)),
            truncated=forecast.truncated,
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


def _fit_kernel(train: log_lib.Log, *, alphabet: int) -> signature.SignatureKernel:
    """Calibrate the signature kernel on the longest suffix of every training case.

    A case's longest suffix follows its first event, since every prefix holds at least one event,
    so its inter-event times are all measured from a real preceding event.
    """
    minutes = [
        train.suffix_inter_event_minutes(
            log_lib.PrefixRef(case_id=log_lib.CaseId(case_id), length=1)
        )
        for case_id in train.case_ids()
    ]
    return signature.SignatureKernel.fit(minutes, alphabet=alphabet)
