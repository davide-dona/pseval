import dataclasses
from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple

import numpy as np
import torch

from pseval._log import case as case_lib
from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._metrics.signature import embedding as embedding_lib
from pseval._metrics.signature import solver
from pseval._task.fitted import vocabulary as vocabulary_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Kernels:
    """A normalized kernel of one prefix's samples, among themselves and with the observed
    suffix: the signature kernel, or one minus a distance between activities.

    Attributes:
        between_samples: `[K, K]` float64 kernel between each pair of samples, one on the
            diagonal.
        to_observed: `[K]` float64 kernel between each sample and the observed suffix.
    """

    between_samples: np.ndarray
    to_observed: np.ndarray


def joint_kernels(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    time_scale: float,
    device: torch.device,
) -> list[Kernels]:
    """Return the signature kernels of each prefix's suffixes over their activities and times.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, one path axis per entry. Every activity outside it,
            observed or sampled, is the one activity `UNK`.
        time_scale: Factor on each `log1p` of an inter-event time in minutes, fitted on train.
        device: The device the kernels are solved on.

    Returns:
        list[Kernels]: The kernels of each prefix, in input order.
    """
    return _kernels(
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


def activity_kernels(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    device: torch.device,
) -> list[Kernels]:
    """Return the signature kernels of each prefix's suffixes over their activities alone.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        vocabulary: The task's vocabulary, one path axis per entry. Every activity outside it,
            observed or sampled, is the one activity `UNK`.
        device: The device the kernels are solved on.

    Returns:
        list[Kernels]: The kernels of each prefix, in input order.
    """
    return _kernels(
        scored_prefixes=scored_prefixes,
        key=lambda suffix: tuple(suffix.activities),
        path=lambda suffix: embedding_lib.activity_path(
            codes=vocabulary.encode(suffix.activities), alphabet=len(vocabulary.names)
        ),
        device=device,
    )


class _PathIndices(NamedTuple):
    """Where a prefix's samples and its observed suffix are in a table of distinct paths.

    Attributes:
        samples: `[K]` int64 distinct path of each sample.
        observed: The distinct path of the observed suffix.
    """

    samples: np.ndarray
    observed: int


def _kernels(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    key: Callable[[case_lib.Suffix], Hashable],
    path: Callable[[case_lib.Suffix], np.ndarray],
    device: torch.device,
) -> list[Kernels]:
    """Return the kernels of each prefix, each distinct suffix of the batch embedded once.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        key: The value two suffixes share when they embed as the same path.
        path: The `[N, C]` points of a suffix's path.
        device: The device the kernels are solved on.

    Returns:
        list[Kernels]: The kernels of each prefix, in input order.
    """
    positions: dict[Hashable, int] = {}
    paths: list[np.ndarray] = []

    def position(suffix: case_lib.Suffix) -> int:
        """The distinct path of a suffix, embedding it on its first occurrence."""
        suffix_key = key(suffix)
        if suffix_key not in positions:
            positions[suffix_key] = len(paths)
            paths.append(path(suffix))
        return positions[suffix_key]

    indices = [
        _PathIndices(
            samples=np.fromiter(
                map(position, scored_prefix.forecast), np.int64, len(scored_prefix.forecast)
            ),
            observed=position(scored_prefix.observed),
        )
        for scored_prefix in scored_prefixes
    ]
    return _normalized_kernels(paths=paths, indices=indices, device=device)


def _normalized_kernels(
    paths: Sequence[np.ndarray], indices: Sequence[_PathIndices], *, device: torch.device
) -> list[Kernels]:
    """Return the normalized kernels of each prefix, solved in one batch.

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Each
    distinct pair of paths is solved once across every prefix, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        paths: The `[N, C]` points of each distinct path.
        indices: Where each prefix's samples and observed suffix are in `paths`.
        device: The device the kernels are solved on.

    Returns:
        list[Kernels]: The kernels of each prefix, in the order of `indices`.

    Raises:
        OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits last
            many years each.
    """
    needed = [pairs for prefix in indices for pairs in _needed_pairs(prefix)]
    # A pair of paths several prefixes need is solved once.
    pairs = np.unique(np.concatenate([np.zeros((0, 2), np.int64), *needed]), axis=0)
    values = solver.pair_kernels(paths=paths, left=pairs[:, 0], right=pairs[:, 1], device=device)
    if not np.isfinite(values).all():
        raise OverflowError('The signature kernel exceeds the float64 range')
    # The rows of `pairs` are sorted with their smaller path first, so their keys are sorted too.
    keys = pairs[:, 0] * len(paths) + pairs[:, 1]

    def kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """The unnormalized kernel between each `left` path and its `right` path."""
        smaller, larger = np.minimum(left, right), np.maximum(left, right)
        return values[np.searchsorted(keys, smaller * len(paths) + larger)]

    def normalized(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """The kernel between each `left` path and its `right` path, each scaled to unit norm."""
        left_norm = np.sqrt(kernel(left=left, right=left))
        right_norm = np.sqrt(kernel(left=right, right=right))
        return kernel(left=left, right=right) / (left_norm * right_norm)

    result = []
    for prefix in indices:
        samples = prefix.samples
        between_samples = normalized(left=samples[:, None], right=samples[None, :])
        np.fill_diagonal(between_samples, 1.0)
        to_observed = normalized(left=samples, right=np.full_like(samples, prefix.observed))
        result.append(Kernels(between_samples=between_samples, to_observed=to_observed))
    return result


def _needed_pairs(prefix: _PathIndices) -> list[np.ndarray]:
    """The pairs of paths a prefix's kernels read, each `[P, 2]` with its smaller path first.

    These are every pair of distinct sample paths, each with itself, and each distinct sample
    path and the observed path with the observed path.
    """
    samples = np.unique(prefix.samples)
    rows, columns = np.triu_indices(len(samples))
    with_observed = np.append(samples, prefix.observed)
    observed = np.full_like(with_observed, prefix.observed)
    return [
        np.column_stack([samples[rows], samples[columns]]),
        np.column_stack([np.minimum(with_observed, observed), np.maximum(with_observed, observed)]),
    ]
