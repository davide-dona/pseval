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

    The kernel is the cosine-normalized signature kernel with the linear static kernel. Pairs
    within a group are solved once per distinct pair of paths, by pySigLib's polynomial solver in
    float64, since the kernel of a long suffix with itself exceeds the float32 range.

    Args:
        embeddings: The same `S` suffixes, each embedding them its own way, as
            `PathEmbedding.embed` and `PathEmbedding.embed_activities` do.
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
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    layouts: list[tuple[np.ndarray, int]] = []
    for embedding, base in zip(embeddings, path_bases, strict=True):
        for start, stop in itertools.pairwise(groups.tolist()):
            distinct, member_index = _first_occurrences(embedding.index[start:stop])
            rows, columns = np.triu_indices(len(distinct))
            left.append(base + distinct[rows])
            right.append(base + distinct[columns])
            layouts.append((member_index, len(distinct)))
    values = solver.pair_kernels(
        points=np.concatenate([embedding.points for embedding in embeddings]),
        offsets=ragged.offsets(
            np.concatenate([np.diff(embedding.offsets) for embedding in embeddings])
        ),
        left=np.concatenate([np.zeros(0, np.int64), *left]),
        right=np.concatenate([np.zeros(0, np.int64), *right]),
        device=device,
    )
    if not np.isfinite(values).all():
        raise OverflowError('The signature kernel exceeds the float64 range')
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


def _first_occurrences(members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the distinct values of a group in order of first occurrence.

    Args:
        members: `[P]` the path of each member of the group.

    Returns:
        tuple[np.ndarray, np.ndarray]: `[D]` the group's distinct paths, in order of first
        occurrence, and `[P]` the position of each member's path among them.
    """
    paths, first, inverse = np.unique(members, return_index=True, return_inverse=True)
    order = np.argsort(first)
    position = np.empty(len(order), np.int64)
    position[order] = np.arange(len(order))
    return paths[order], position[inverse]
