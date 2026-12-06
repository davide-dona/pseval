import dataclasses
import pathlib
from typing import ClassVar, Self

import numpy as np

from pseval import _artifact as artifact
from pseval._benchmark.fitted import vocabulary as vocabulary_lib
from pseval._log import log as log_lib


@dataclasses.dataclass(frozen=True)
class Metadata:
    """The state of a benchmark fitted on its train split, apart from the Declare model.

    Attributes:
        vocabulary: The train activities and `UNK`, which every other activity is coded as.
        time_scale: Factor on each `log1p` of an inter-event time in minutes in the signature
            kernel's path embedding.
        max_suffix_length: The most events a sample may hold: the longest suffix a train case has.
    """

    FILE: ClassVar[str] = 'metadata.json'

    vocabulary: vocabulary_lib.Vocabulary
    time_scale: float
    max_suffix_length: int

    @classmethod
    def fit(cls, train: log_lib.Log) -> Self:
        """Fit the metadata on the train split.

        Args:
            train: The train split, the only data the fit reads.

        Returns:
            Metadata: The fitted metadata.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        return cls(
            vocabulary=vocabulary_lib.Vocabulary.fit(train),
            time_scale=_fit_time_scale(train),
            # A prefix holds at least one event, so the longest suffix is the longest case minus
            # one.
            max_suffix_length=int(np.diff(train.case_offsets()).max()) - 1,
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
    # `case_offsets()[:-1]` is the row of each case's first event.
    minutes = np.delete(train.inter_event_minutes(), train.case_offsets()[:-1])
    return 1.0 / float(np.log1p(minutes).mean())
