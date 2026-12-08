import dataclasses
from collections.abc import Sequence

import numpy as np
import torch

from pseval.metrics._signature import embedding as embedding_lib
from pseval.metrics._signature import solver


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
    embeddings: Sequence[embedding_lib.Paths], *, device: torch.device
) -> list[list[Kernels]]:
    """Return the normalized kernels of each pairing under every embedding, solved in one batch.

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Each
    distinct pair of paths is solved once across every pairing, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        embeddings: The same pairings, each embedding them its own way, as the joint and activity
            paths of `PathEmbedding.embed` do.
        device: The device the kernels are solved on.

    Returns:
        list[list[Kernels]]: For each embedding, the kernels of each pairing, in pairing order.

    Raises:
        OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits last
            many years each.
    """
    # Every embedding's paths in one list, each embedding's after the previous one's, and each
    # pairing's paths indexed into it.
    paths: list[np.ndarray] = []
    pairings: list[list[embedding_lib.PathPairing]] = []
    for embedding in embeddings:
        base = len(paths)
        paths.extend(embedding.points)
        pairings.append(
            [
                embedding_lib.PathPairing(
                    samples=base + pairing.samples, observed=base + pairing.observed
                )
                for pairing in embedding.pairings
            ]
        )
    needed = [
        pairs
        for embedding_pairings in pairings
        for pairing in embedding_pairings
        for pairs in _needed_pairs(pairing)
    ]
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
    for embedding_pairings in pairings:
        embedding_kernels = []
        for pairing in embedding_pairings:
            samples = pairing.samples
            between_samples = normalized(left=samples[:, None], right=samples[None, :])
            np.fill_diagonal(between_samples, 1.0)
            to_observed = normalized(left=samples, right=np.full_like(samples, pairing.observed))
            embedding_kernels.append(
                Kernels(between_samples=between_samples, to_observed=to_observed)
            )
        result.append(embedding_kernels)
    return result


def _needed_pairs(pairing: embedding_lib.PathPairing) -> list[np.ndarray]:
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
