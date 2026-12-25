from collections.abc import Callable, Hashable, Sequence

import numpy as np
import torch

from suffixeval._log import case as case_lib
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.kernels import matrix as matrix_lib
from suffixeval.probabilistic._metrics.kernels.signature import solver


def kernel_matrices(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    key: Callable[[case_lib.Suffix], Hashable],
    path: Callable[[case_lib.Suffix], np.ndarray],
    device: torch.device,
) -> list[matrix_lib.KernelMatrix]:
    """Return each prefix's cosine-normalized signature kernel matrix over the paths of its
    suffixes, each distinct suffix of the batch embedded once.

    Args:
        scored_prefixes: The scored prefixes whose samples and observed suffix are compared.
        key: The value two suffixes share when they embed as the same path.
        path: The `[N, C]` points of a suffix's path.
        device: The device the kernels are solved on.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in input order.
    """
    distinct = matrix_lib.distinct_suffixes(scored_prefixes=scored_prefixes, key=key)
    return _normalized_kernel_matrices(
        paths=[path(suffix) for suffix in distinct.suffixes],
        indices=distinct.indices,
        device=device,
    )


def _normalized_kernel_matrices(
    paths: Sequence[np.ndarray],
    indices: Sequence[matrix_lib.SuffixIndices],
    *,
    device: torch.device,
) -> list[matrix_lib.KernelMatrix]:
    """Return the normalized kernel matrix of each prefix, solved in one batch.

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Each
    distinct pair of paths is solved once across every prefix, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        paths: The `[N, C]` points of each distinct path.
        indices: Where each prefix's samples and observed suffix are in `paths`.
        device: The device the kernels are solved on.

    Returns:
        list[matrix_lib.KernelMatrix]: The kernel matrix of each prefix, in the order of
        `indices`.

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
        result.append(
            matrix_lib.KernelMatrix(between_samples=between_samples, to_observed=to_observed)
        )
    return result


def _needed_pairs(prefix: matrix_lib.SuffixIndices) -> list[np.ndarray]:
    """The pairs of paths a prefix's kernel matrix reads, each `[P, 2]` with its smaller path first.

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
