import dataclasses
import functools
import json
import pathlib
from typing import Self

import declarray
import numpy as np

from pseval.benchmark import vocabulary as vocabulary_lib
from pseval.log import log as log_lib
from pseval.metrics.signature import embedding as embedding_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Calibration:
    """The state scoring reads, fitted on a benchmark's train split.

    Attributes:
        vocabulary: The train activities, which name the embedding's axes, and `UNK`, which every
            other activity is scored as.
        declare: The Declare model mined on train at the protocol's thresholds, on activity
            names, whose rules full conformance checks.
        embedding: The path embedding of the signature kernel, calibrated on train.
    """

    vocabulary: vocabulary_lib.Vocabulary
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
            Calibration: The fitted calibration.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        train_vocabulary = vocabulary_lib.Vocabulary.fit(train)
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
        """Write the calibration as a benchmark stores it.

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
        """Read a calibration written by `save`.

        Args:
            path: The vocabulary and the embedding's time scale.
            declare: The Declare model.

        Returns:
            Calibration: The stored calibration.
        """
        payload = json.loads(path.read_bytes())
        names = tuple(payload['vocabulary'])
        return cls(
            vocabulary=vocabulary_lib.Vocabulary(names=names),
            declare=declarray.DeclareModel.load(declare),
            embedding=embedding_lib.PathEmbedding(
                time_scale=float(payload['path_embedding']['time_scale']), alphabet=len(names)
            ),
        )

    @functools.cached_property
    def declare_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the Declare model."""
        return declarray.Checker(self.declare)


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
