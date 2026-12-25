from collections.abc import Sequence

import torch

from suffixeval._metrics import edit_distance
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.kernels import distance as distance_lib
from suffixeval.probabilistic._metrics.kernels import matrix as matrix_lib
from suffixeval.probabilistic._metrics.kernels.signature import embedding as embedding_lib
from suffixeval.probabilistic._metrics.kernels.signature import kernel as signature_kernel


def joint_kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    time_scale: float,
    device: torch.device,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's signature kernel matrix over the activities and times of its suffixes.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, one path axis per entry. Every activity outside it,
            observed or sampled, is the one activity `UNK`.
        time_scale: Factor on each `log1p` of an inter-event time in minutes, fitted on train.
        device: The device the kernels are solved on.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    return signature_kernel.kernel_matrices(
        scored_prefixes=scored_prefixes,
        key=lambda suffix: (tuple(suffix.activities), suffix.inter_event_minutes.tobytes()),
        path=lambda suffix: embedding_lib.joint_path(
            codes=vocabulary.encode(suffix.activities),
            minutes=suffix.inter_event_minutes,
            time_scale=time_scale,
            alphabet=len(vocabulary.names),
        ),
        device=device,
    )


def activity_kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    device: torch.device,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's signature kernel matrix over the activities of its suffixes alone.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, one path axis per entry. Every activity outside it,
            observed or sampled, is the one activity `UNK`.
        device: The device the kernels are solved on.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    return signature_kernel.kernel_matrices(
        scored_prefixes=scored_prefixes,
        key=lambda suffix: tuple(suffix.activities),
        path=lambda suffix: embedding_lib.activity_path(
            codes=vocabulary.encode(suffix.activities), alphabet=len(vocabulary.names)
        ),
        device=device,
    )


def exact_kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's kernel matrix `1 - d` for the exact distance `d` between activities:
    0 between equal suffixes and 1 between any two different ones.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary. Every activity outside it, observed or sampled, is the
            one activity `UNK`.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    return distance_lib.kernel_matrices(
        scored_prefixes=scored_prefixes, vocabulary=vocabulary, distance=distance_lib.exact
    )


def bigram_kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's kernel matrix `1 - d` for the bigram distance `d` between
    activities: the total variation distance between the frequencies of consecutive activity
    pairs.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary. Every activity outside it, observed or sampled, is the
            one activity `UNK`.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    alphabet = len(vocabulary.names)
    return distance_lib.kernel_matrices(
        scored_prefixes=scored_prefixes,
        vocabulary=vocabulary,
        distance=lambda *, left, right: distance_lib.bigram(
            left=left, right=right, alphabet=alphabet
        ),
    )


def damerau_levenshtein_kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's kernel matrix `1 - d` for the normalized Damerau-Levenshtein
    distance `d` between activities.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary. Every activity outside it, observed or sampled, is the
            one activity `UNK`.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    return distance_lib.kernel_matrices(
        scored_prefixes=scored_prefixes,
        vocabulary=vocabulary,
        distance=edit_distance.damerau_levenshtein,
    )
