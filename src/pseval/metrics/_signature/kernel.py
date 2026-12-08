import dataclasses
from collections.abc import Sequence
from typing import NamedTuple

import torch

from pseval._log import case as case_lib
from pseval._task.fitted import vocabulary as vocabulary_lib
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._signature import embedding as embedding_lib
from pseval.metrics._signature import gram


class PairingKernels(NamedTuple):
    """One prefix's signature kernels under both path embeddings.

    Attributes:
        joint: The kernel of the suffixes' activities and times.
        activity: The kernel of the suffixes' activities alone.
    """

    joint: gram.Kernels
    activity: gram.Kernels


@dataclasses.dataclass(frozen=True)
class SignatureKernel:
    """The signature kernel comparing each prefix's samples among themselves and with its observed
    suffix.

    Activities are told apart by the vocabulary: every activity outside it, observed or sampled,
    is the one activity `UNK`.

    Attributes:
        vocabulary: The task's vocabulary, one path axis per entry.
        time_scale: Factor on each `log1p` of an inter-event time in minutes, fitted on train.
    """

    vocabulary: vocabulary_lib.Vocabulary
    time_scale: float

    def kernels(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> list[PairingKernels]:
        """Return the kernels of each pairing, solved in one batch.

        Each distinct suffix of the batch is embedded once, and each distinct pair of paths is
        solved once across both embeddings.

        Args:
            pairings: Prefixes, their samples, and their observed suffixes.
            device: The device the kernels are solved on.

        Returns:
            list[PairingKernels]: The kernels of each pairing, in input order.
        """
        embedding = embedding_lib.PathEmbedding(
            time_scale=self.time_scale, alphabet=len(self.vocabulary.names)
        )
        paths = embedding.embed(
            [
                embedding_lib.CodedPairing(
                    samples=[self._coded(sample) for sample in pairing.forecast],
                    observed=self._coded(pairing.observed),
                )
                for pairing in pairings
            ]
        )
        joint, activity = gram.kernels(embeddings=[paths.joint, paths.activity], device=device)
        return [
            PairingKernels(joint=joint_kernels, activity=activity_kernels)
            for joint_kernels, activity_kernels in zip(joint, activity, strict=True)
        ]

    def _coded(self, suffix: case_lib.Suffix) -> embedding_lib.CodedSuffix:
        """Code a suffix's activities by the vocabulary.

        Args:
            suffix: A sample or an observed suffix.

        Returns:
            embedding_lib.CodedSuffix: The suffix's codes, any activity outside the vocabulary
            coded as `UNK`, and its inter-event minutes.
        """
        return embedding_lib.CodedSuffix(
            codes=self.vocabulary.encode(suffix.activities), minutes=suffix.inter_event_minutes
        )
