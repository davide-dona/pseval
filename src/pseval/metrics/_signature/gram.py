import itertools
from collections.abc import Sequence

import numpy as np
import torch

from pseval import _ragged as ragged
from pseval.metrics._signature import embedding as embedding_lib
from pseval.metrics._signature import solver


def grams(
    embeddings: Sequence[embedding_lib.Paths], groups: np.ndarray, *, device: torch.device
) -> list[list[np.ndarray]]:
    """Return the normalized kernel matrix of each group of suffixes under every embedding,
    solved in one batch.

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Each
    distinct pair of paths is solved once across every group, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        embeddings: The same `S` suffixes, each embedding them its own way, as the joint and
            activity paths of `PathEmbedding.embed` do.
        groups: `[G + 1]` suffix where each group starts, then the past-the-end suffix.
        device: The device the kernels are solved on.

    Returns:
        list[list[np.ndarray]]: For each embedding, one symmetric `[P, P]` float64 matrix per
        group of `P` suffixes, with a unit diagonal.

    Raises:
        OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits last
            many years each.
    """
    # Every embedding's paths in one table, each embedding's after the previous one's.
    path_counts = np.fromiter((len(e.offsets) - 1 for e in embeddings), np.int64)
    path_bases = ragged.offsets(path_counts)[:-1]
    group_pairs: list[np.ndarray] = []
    layouts: list[tuple[np.ndarray, int]] = []
    for embedding, base in zip(embeddings, path_bases, strict=True):
        for start, stop in itertools.pairwise(groups.tolist()):
            # The group's distinct paths, sorted, and the position of each member's path among
            # them, so each pair below has its smaller path first.
            distinct, member_index = np.unique(embedding.index[start:stop], return_inverse=True)
            rows, columns = np.triu_indices(len(distinct))
            group_pairs.append(np.column_stack([base + distinct[rows], base + distinct[columns]]))
            layouts.append((member_index, len(distinct)))
    # A pair of paths shared by several groups is solved once.
    pairs, pair_index = np.unique(
        np.concatenate([np.zeros((0, 2), np.int64), *group_pairs]),
        axis=0,
        return_inverse=True,
    )
    pair_values = solver.pair_kernels(
        points=np.concatenate([embedding.points for embedding in embeddings]),
        offsets=ragged.offsets(
            np.concatenate([np.diff(embedding.offsets) for embedding in embeddings])
        ),
        left=pairs[:, 0],
        right=pairs[:, 1],
        device=device,
    )
    if not np.isfinite(pair_values).all():
        raise OverflowError('The signature kernel exceeds the float64 range')
    values = pair_values[pair_index.reshape(-1)]  # [Q] value of each group's pair, group by group
    normalized_grams = []
    cursor = 0
    for index, size in layouts:
        rows, columns = np.triu_indices(size)
        full = np.zeros((size, size))
        full[rows, columns] = values[cursor : cursor + len(rows)]
        full[columns, rows] = full[rows, columns]
        cursor += len(rows)
        norms = np.sqrt(np.diag(full))
        normalized = full / np.outer(norms, norms)
        np.fill_diagonal(normalized, 1.0)
        normalized_grams.append(normalized[np.ix_(index, index)])
    num_groups = len(groups) - 1
    return [normalized_grams[i * num_groups : (i + 1) * num_groups] for i in range(len(embeddings))]
