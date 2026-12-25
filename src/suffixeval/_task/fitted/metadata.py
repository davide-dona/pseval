import dataclasses
import pathlib
from typing import ClassVar, Self

import numpy as np

from suffixeval import _artifact as artifact
from suffixeval._log import log as log_lib
from suffixeval._task import splits as splits_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib


@dataclasses.dataclass(frozen=True)
class Metadata:
    """The numbers of a task: its state fitted on the train split, apart from the Declare model,
    and the observed conformance of its evaluation splits.

    Attributes:
        vocabulary: The train activities and `UNK`, which every other activity is coded as.
        time_scale: Factor on each `log1p` of an inter-event time in minutes in the signature
            kernel's path embedding.
        max_suffix_length: The most events a sample may hold: the longest suffix a train case has.
        validation_conformance: The share of scored validation prefixes whose case satisfies the
            Declare model.
        test_conformance: The share of scored test prefixes whose case satisfies the Declare
            model.
    """

    FILE: ClassVar[str] = 'metadata.json'

    vocabulary: vocabulary_lib.Vocabulary
    time_scale: float
    max_suffix_length: int
    validation_conformance: float
    test_conformance: float

    @classmethod
    def fit(cls, splits: splits_lib.Splits, declare_model: declare_lib.DeclareModel) -> Self:
        """Fit the metadata on the train split, and measure the observed conformance of the
        validation and test splits.

        Args:
            splits: The task's splits. Only the train split is fitted on.
            declare_model: The Declare model mined on the train split.

        Returns:
            Metadata: The task's metadata.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        train = splits.train
        return cls(
            vocabulary=vocabulary_lib.Vocabulary.fit(train),
            time_scale=_fit_time_scale(train),
            # A prefix holds at least one event, so the longest suffix is the longest case minus
            # one.
            max_suffix_length=max(map(len, train.cases)) - 1,
            validation_conformance=declare_model.conformance_rate(splits.validation),
            test_conformance=declare_model.conformance_rate(splits.test),
        )

    def save(self, path: pathlib.Path) -> None:
        """Write the metadata as JSON.

        Args:
            path: The destination file.
        """
        artifact.write_json(
            path=path,
            payload={
                'vocabulary': list(self.vocabulary.names),
                'time_scale': self.time_scale,
                'max_suffix_length': self.max_suffix_length,
                'validation_conformance': self.validation_conformance,
                'test_conformance': self.test_conformance,
            },
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read metadata written by `save`.

        Args:
            path: The metadata file.

        Returns:
            Metadata: The stored metadata.
        """
        payload = artifact.read_json(path)
        return cls(
            vocabulary=vocabulary_lib.Vocabulary(names=tuple(payload['vocabulary'])),
            time_scale=payload['time_scale'],
            max_suffix_length=payload['max_suffix_length'],
            validation_conformance=payload['validation_conformance'],
            test_conformance=payload['test_conformance'],
        )


def _fit_time_scale(train: log_lib.Log) -> float:
    """Fit the time scale as the inverse mean `log1p` of the train inter-event minutes.

    The mean time step then has the length of an activity step. Each case's first event is left
    out: every prefix holds at least one event, so a suffix never starts there, and its minutes
    are not measured from a preceding event of the case.

    Args:
        train: The train split.

    Returns:
        float: The time scale.
    """
    minutes = np.concatenate([case.inter_event_minutes[1:] for case in train.cases])
    return 1.0 / float(np.log1p(minutes).mean())
