import abc
import dataclasses
from collections.abc import Hashable, Sequence

import numpy as np
import torch

from pseval._log import case as case_lib
from pseval._task.fitted import vocabulary as vocabulary_lib
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._signature import embedding as embedding_lib
from pseval.metrics._signature import gram


@dataclasses.dataclass(frozen=True)
class SignatureKernel(abc.ABC):
    """A signature kernel comparing each prefix's samples among themselves and with its observed
    suffix, each suffix embedded as a path.

    Activities are told apart by the vocabulary: every activity outside it, observed or sampled,
    is the one activity `UNK`.

    Attributes:
        vocabulary: The task's vocabulary, one path axis per entry.
    """

    vocabulary: vocabulary_lib.Vocabulary

    def kernels(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> list[gram.Kernels]:
        """Return the kernels of each pairing, solved in one batch.

        Each distinct suffix of the batch is embedded once.

        Args:
            pairings: The pairings to compare.
            device: The device the kernels are solved on.

        Returns:
            list[gram.Kernels]: The kernels of each pairing, in input order.
        """
        positions: dict[Hashable, int] = {}
        paths: list[np.ndarray] = []

        def position(suffix: case_lib.Suffix) -> int:
            """The distinct path of a suffix, embedding it on its first occurrence."""
            key = self._key(suffix)
            if key not in positions:
                positions[key] = len(paths)
                paths.append(self._path(suffix))
            return positions[key]

        path_pairings = [
            gram.PathPairing(
                samples=np.fromiter(
                    map(position, pairing.forecast), np.int64, len(pairing.forecast)
                ),
                observed=position(pairing.observed),
            )
            for pairing in pairings
        ]
        return gram.kernels(paths=paths, pairings=path_pairings, device=device)

    @abc.abstractmethod
    def _key(self, suffix: case_lib.Suffix) -> Hashable:
        """The value two suffixes share when they embed as the same path."""

    @abc.abstractmethod
    def _path(self, suffix: case_lib.Suffix) -> np.ndarray:
        """The `[N, C]` points of a suffix's path."""


@dataclasses.dataclass(frozen=True)
class JointKernel(SignatureKernel):
    """The signature kernel of the suffixes' activities and times.

    Attributes:
        time_scale: Factor on each `log1p` of an inter-event time in minutes, fitted on train.
    """

    time_scale: float

    def _key(self, suffix: case_lib.Suffix) -> Hashable:
        return tuple(suffix.activities), suffix.inter_event_minutes.tobytes()

    def _path(self, suffix: case_lib.Suffix) -> np.ndarray:
        return embedding_lib.joint_path(
            codes=self.vocabulary.encode(suffix.activities),
            minutes=suffix.inter_event_minutes,
            time_scale=self.time_scale,
            alphabet=len(self.vocabulary.names),
        )


@dataclasses.dataclass(frozen=True)
class ActivityKernel(SignatureKernel):
    """The signature kernel of the suffixes' activities alone, ignoring their times."""

    def _key(self, suffix: case_lib.Suffix) -> Hashable:
        return tuple(suffix.activities)

    def _path(self, suffix: case_lib.Suffix) -> np.ndarray:
        return embedding_lib.activity_path(
            codes=self.vocabulary.encode(suffix.activities), alphabet=len(self.vocabulary.names)
        )
