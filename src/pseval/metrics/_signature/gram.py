import dataclasses
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

from pseval.metrics._signature import solver


class PathPairing(NamedTuple):
    """Where a prefix's samples and its observed suffix are in a table of distinct paths.

    Attributes:
        samples: `[K]` int64 distinct path of each sample.
        observed: The distinct path of the observed suffix.
    """

    samples: np.ndarray
    observed: int


@dataclasses.dataclass(frozen=True, eq=False)
class Kernels:
    """The normalized signature kernel of one prefix's samples, among themselves and with the
    observed suffix.

    Attributes:
        between_samples: `[K, K]` float64 kernel between each pair of samples, one on the
            diagonal.
        to_observed: `[K]` float64 kernel between each sample and the observed suffix.
    """

    between_samples: np.ndarray
    to_observed: np.ndarray


def kernels(
    paths: Sequence[np.ndarray], pairings: Sequence[PathPairing], *, device: torch.device
) -> list[Kernels]:
    """Return the normalized kernels of each pairing, solved in one batch.

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Each
    distinct pair of paths is solved once across every pairing, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        paths: The `[N, C]` points of each distinct path.
        pairings: Where each pairing's samples and observed suffix are in `paths`.
        device: The device the kernels are solved on.

    Returns:
        list[Kernels]: The kernels of each pairing, in pairing order.

    Raises:
        OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits last
            many years each.
    """
    needed = [pairs for pairing in pairings for pairs in _needed_pairs(pairing)]
    # A pair of paths several pairings need is solved once.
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
    for pairing in pairings:
        samples = pairing.samples
        between_samples = normalized(left=samples[:, None], right=samples[None, :])
        np.fill_diagonal(between_samples, 1.0)
        to_observed = normalized(left=samples, right=np.full_like(samples, pairing.observed))
        result.append(Kernels(between_samples=between_samples, to_observed=to_observed))
    return result


def _needed_pairs(pairing: PathPairing) -> list[np.ndarray]:
    """The pairs of paths a pairing's kernels read, each `[P, 2]` with its smaller path first.

    These are every pair of distinct sample paths, each with itself, and each distinct sample
    path and the observed path with the observed path.
    """
    samples = np.unique(pairing.samples)
    rows, columns = np.triu_indices(len(samples))
    with_observed = np.append(samples, pairing.observed)
    observed = np.full_like(with_observed, pairing.observed)
    return [
        np.column_stack([samples[rows], samples[columns]]),
        np.column_stack([np.minimum(with_observed, observed), np.maximum(with_observed, observed)]),
    ]
