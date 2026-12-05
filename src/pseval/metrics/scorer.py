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
from pseval.log import log as log_lib
from pseval.metrics import base as metrics_base
from pseval.metrics import inputs as inputs_lib
from pseval.metrics import vocabulary
from pseval.metrics.signature import embedding as embedding_lib
from pseval.model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """The scoring state fitted on a benchmark's train split, and the scoring it drives.

    Attributes:
        vocabulary: The train activities, which name the embedding's axes, and `UNK`, which every
            other activity is scored as.
        declare: The Declare model mined on train at the protocol's thresholds, on activity
            names, whose rules full conformance checks.
        embedding: The path embedding of the signature kernel, calibrated on train.
    """

    vocabulary: vocabulary.Vocabulary
    declare: declarray.DeclareModel
    embedding: embedding_lib.PathEmbedding

    @classmethod
    def fit(
        cls,
        train: log_lib.Log,
        *,
        declare_min_support: float,
        declare_min_confidence: float,
        declare_max_cardinality: int,
    ) -> Self:
        """Read the vocabulary, mine the Declare model, and calibrate the path embedding.

        Args:
            train: The train split.
            declare_min_support: Least non-vacuous support a Declare constraint reaches.
            declare_min_confidence: Least confidence a Declare constraint reaches.
            declare_max_cardinality: Largest occurrence count of the cardinality templates.

        Returns:
            Scorer: The fitted scorer.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        train_vocabulary = vocabulary.Vocabulary.fit(train)
        traces = [
            trace.tolist() for trace in np.split(train.activities(), train.case_offsets()[1:-1])
        ]
        return cls(
            vocabulary=train_vocabulary,
            declare=declarray.mine(
                traces,
                min_support=declare_min_support,
                min_confidence=declare_min_confidence,
                max_cardinality=declare_max_cardinality,
            ),
            embedding=_fit_embedding(train, alphabet=len(train_vocabulary.names)),
        )

    def save(self, *, path: pathlib.Path, declare: pathlib.Path) -> None:
        """Write the fitted scorer as a benchmark stores it.

        Args:
            path: Destination of the vocabulary and the embedding's time scale.
            declare: Destination of the Declare model, on activity names.
        """
        self.declare.save(declare)
        # The embedding's alphabet is not stored: it is the vocabulary size, one axis per entry.
        payload = {
            'vocabulary': list(self.vocabulary.names),
            'path_embedding': {'time_scale': self.embedding.time_scale},
        }
        path.write_text(json.dumps(payload, indent=4) + '\n')

    @classmethod
    def load(cls, *, path: pathlib.Path, declare: pathlib.Path) -> Self:
        """Read a fitted scorer written by `save`.

        Args:
            path: The vocabulary and the embedding's time scale.
            declare: The Declare model.

        Returns:
            Scorer: The stored scorer.
        """
        payload = json.loads(path.read_bytes())
        names = tuple(payload['vocabulary'])
        return cls(
            vocabulary=vocabulary.Vocabulary(names=names),
            declare=declarray.DeclareModel.load(declare),
            embedding=embedding_lib.PathEmbedding(
                time_scale=float(payload['path_embedding']['time_scale']), alphabet=len(names)
            ),
        )

    @functools.cached_property
    def declare_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the Declare model."""
        return declarray.Checker(self.declare)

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
            per metric, in `base.metric_names()` order.
        """
        pairings = [self._pairing(log=log, forecast=forecast) for forecast in forecasts]
        batch = inputs_lib.MetricInputs.of_batch(
            pairings,
            declare_checker=self.declare_checker,
            embedding=self.embedding,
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
            [metrics_base.compute(inputs) for inputs in batch],
            columns=metrics_base.metric_names(),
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


def _fit_embedding(train: log_lib.Log, *, alphabet: int) -> embedding_lib.PathEmbedding:
    """Calibrate the path embedding on the longest suffix of every training case.

    A case's longest suffix follows its first event, since every prefix holds at least one event,
    so its inter-event times are all measured from a real preceding event.
    """
    minutes = [
        train.suffix_inter_event_minutes(
            log_lib.PrefixRef(case_id=log_lib.CaseId(case_id), length=1)
        )
        for case_id in train.case_ids()
    ]
    return embedding_lib.PathEmbedding.fit(minutes, alphabet=alphabet)
