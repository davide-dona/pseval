import dataclasses
import itertools
from collections.abc import Sequence
from typing import Self

import numpy as np
import pysiglib
import torch

from pseval import ragged

# Factor applied to every path, so an activity step has length 1/2. Scaling a path by `s` scales
# signature level `m` by `s**m`, so it sets which levels dominate the kernel: at 1/2, swapping two
# adjacent activities keeps the normalized kernel near 0.95, while unrelated suffixes fall
# towards 0 as they grow.
PATH_SCALE = 0.5

# Highest polynomial degree pySigLib's solver keeps on each cell of the PDE grid.
SOLVER_ORDER = 8

# Upper bound on the grid cells of one solver call, which bounds its device memory.
CHUNK_CELLS = 1 << 26

# The current CUDA device, where kernels are solved.
_DEVICE = torch.device('cuda')


@dataclasses.dataclass(frozen=True, eq=False)
class Paths:
    """Suffixes embedded as paths, each distinct suffix embedded once.

    Attributes:
        points: `[N, 1 + alphabet]` float64 points of every distinct path, one path after another.
        offsets: `[D + 1]` int64 point where each distinct path starts, then the past-the-end
            point.
        index: `[S]` int64 distinct path of each embedded suffix, in the order embedded.
    """

    points: np.ndarray
    offsets: np.ndarray
    index: np.ndarray


@dataclasses.dataclass(frozen=True)
class SignatureKernel:
    """Cosine-normalized signature kernel between suffixes, with the linear static kernel.

    A suffix is embedded as a path through `PATH_SCALE * [tau, counts]`: `tau` accumulates
    `time_scale * log1p(minutes)` over its inter-event times, and `counts` holds the cumulative
    occurrences of each activity, one axis per vocabulary entry. Each event first advances `tau`,
    then steps its activity count. An activity path drops the waits: it is the counting path alone,
    with a zero time axis that the linear static kernel ignores, so both embeddings share solver
    calls. The time scale is fitted on the train split. Kernels are
    solved by pySigLib's polynomial solver on CUDA, in float64, since the kernel of a long suffix
    with itself exceeds the float32 range.
    """

    time_scale: float
    alphabet: int

    @classmethod
    def fit(cls, minutes: Sequence[np.ndarray], *, alphabet: int) -> Self:
        """Fit the time scale on training suffixes, the inverse mean `log1p` of their minutes.

        The mean time step then has the length of an activity step.

        Args:
            minutes: The `[L]` inter-event minutes of each suffix.
            alphabet: Number of activity axes.
        """
        pooled = np.concatenate([np.zeros(0), *minutes])
        return cls(time_scale=1.0 / float(np.log1p(pooled).mean()), alphabet=alphabet)

    @classmethod
    def from_dict(cls, value: dict[str, float]) -> Self:
        """Read a stored calibration."""
        return cls(time_scale=float(value['time_scale']), alphabet=int(value['alphabet']))

    def as_dict(self) -> dict[str, float]:
        """The calibration as stored in a benchmark."""
        return {'time_scale': self.time_scale, 'alphabet': self.alphabet}

    def embed(self, codes: np.ndarray, minutes: np.ndarray, offsets: np.ndarray) -> Paths:
        """Embed suffixes as paths of their times and activity counts.

        Args:
            codes: `[E]` vocabulary code of each event of every suffix, each in `[0, alphabet)`.
            minutes: `[E]` nonnegative minutes before each event.
            offsets: `[S + 1]` event where each suffix starts, then the past-the-end event.

        Returns:
            Paths: Each distinct suffix of `L` events as `[2L + 1, 1 + alphabet]` points scaled by
            `PATH_SCALE`: the origin, then for each event its point after the time step and its
            point after the activity step.
        """
        first, index = _distinct(offsets=offsets, columns=[codes, minutes])
        rows, event_offsets = ragged.gather(starts=offsets[:-1][first], stops=offsets[1:][first])
        codes, minutes, lengths = codes[rows], minutes[rows], np.diff(event_offsets)
        suffix = ragged.ids(event_offsets)  # [E] the distinct suffix of each event
        position = ragged.positions(event_offsets)  # [E] its position there
        # Summed along padded rows, each suffix's times add up exactly as on their own.
        steps = np.zeros((len(lengths), lengths.max(initial=0)))
        steps[suffix, position] = np.log1p(minutes)
        tau = self.time_scale * np.cumsum(steps, axis=1)[suffix, position]  # [E]
        point_offsets = ragged.offsets(2 * lengths + 1)
        time_rows = point_offsets[suffix] + 1 + 2 * position  # [E] point after each time step
        # Column-major, so the counts accumulate along contiguous memory.
        points = np.zeros((point_offsets[-1], 1 + self.alphabet), order='F')
        points[time_rows, 0] = tau
        points[time_rows + 1, 0] = tau
        _accumulate_counts(
            counts=points[:, 1:],
            codes=codes,
            rows=time_rows + 1,
            paths=suffix,
            offsets=point_offsets,
        )
        points *= PATH_SCALE
        return Paths(points=points, offsets=point_offsets, index=index)

    def embed_activities(self, codes: np.ndarray, offsets: np.ndarray) -> Paths:
        """Embed suffixes as paths of their activity counts alone.

        Args:
            codes: `[E]` vocabulary code of each event of every suffix, each in `[0, alphabet)`.
            offsets: `[S + 1]` event where each suffix starts, then the past-the-end event.

        Returns:
            Paths: Each distinct activity sequence of `L` events as `[L + 1, 1 + alphabet]`
            points scaled by `PATH_SCALE`: the origin, then the point after each activity step,
            all with a zero time coordinate.
        """
        first, index = _distinct(offsets=offsets, columns=[codes])
        rows, event_offsets = ragged.gather(starts=offsets[:-1][first], stops=offsets[1:][first])
        codes, lengths = codes[rows], np.diff(event_offsets)
        suffix = ragged.ids(event_offsets)  # [E] the distinct suffix of each event
        position = ragged.positions(event_offsets)  # [E] its position there
        point_offsets = ragged.offsets(lengths + 1)
        # Column-major, so the counts accumulate along contiguous memory.
        points = np.zeros((point_offsets[-1], 1 + self.alphabet), order='F')
        _accumulate_counts(
            counts=points[:, 1:],
            codes=codes,
            rows=point_offsets[suffix] + 1 + position,
            paths=suffix,
            offsets=point_offsets,
        )
        points *= PATH_SCALE
        return Paths(points=points, offsets=point_offsets, index=index)

    def grams(self, embeddings: Sequence[Paths], groups: np.ndarray) -> list[list[np.ndarray]]:
        """Return the normalized kernel matrix of each group of suffixes under every embedding,
        solved in one batch.

        Pairs within a group are solved once per distinct pair of paths.

        Args:
            embeddings: The same `S` suffixes, each embedding them its own way, as `embed` and
                `embed_activities` do.
            groups: `[G + 1]` suffix where each group starts, then the past-the-end suffix.

        Returns:
            list[list[np.ndarray]]: For each embedding, one symmetric `[P, P]` float64 matrix per
            group of `P` suffixes, with a unit diagonal.

        Raises:
            OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits
                last many years each.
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
        values = self._pairs(
            points=np.concatenate([embedding.points for embedding in embeddings]),
            offsets=ragged.offsets(
                np.concatenate([np.diff(embedding.offsets) for embedding in embeddings])
            ),
            left=np.concatenate([np.zeros(0, np.int64), *left]),
            right=np.concatenate([np.zeros(0, np.int64), *right]),
        )
        if not np.isfinite(values).all():
            raise OverflowError('The signature kernel exceeds the float64 range')
        grams = []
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
            grams.append(normalized[np.ix_(index, index)])
        num_groups = len(groups) - 1
        return [grams[i * num_groups : (i + 1) * num_groups] for i in range(len(embeddings))]

    def _pairs(
        self, points: np.ndarray, offsets: np.ndarray, left: np.ndarray, right: np.ndarray
    ) -> np.ndarray:
        """Return the unnormalized signature kernel of each pair of paths.

        Pairs are solved in chunks of similar grid size, each padded by repeating its paths'
        last points, which adds zero increments and leaves the kernel unchanged.

        Args:
            points: `[N, 1 + alphabet]` points of every path, one path after another.
            offsets: `[D + 1]` point where each path starts, then the past-the-end point.
            left: `[P]` index of each pair's first path.
            right: `[P]` index of each pair's second path.

        Returns:
            `[P]` float64 kernel values in pair order.
        """
        sizes, starts = np.diff(offsets), offsets[:-1]
        points = torch.from_numpy(points).to(_DEVICE, torch.float64)

        def padded(chosen: np.ndarray) -> torch.Tensor:
            width = np.arange(sizes[chosen].max())
            offsets = np.minimum(width[None, :], sizes[chosen, None] - 1)  # [B, width]
            return points[torch.from_numpy(starts[chosen, None] + offsets).to(_DEVICE)]

        swap = sizes[left] < sizes[right]
        long, short = np.where(swap, right, left), np.where(swap, left, right)
        order = np.lexsort((sizes[short], sizes[long]))
        long, short = long[order], short[order]
        # A chunk [start, stop) fits when (stop - start) * rows**2 cells of its longest path fit
        # the budget. `latest[i]` is the earliest start a chunk ending at pair i may have, and it
        # strictly increases since rows only grow along the sorted pairs.
        capacity = CHUNK_CELLS // sizes[long] ** 2
        latest = np.arange(1, len(order) + 1) - np.maximum(capacity, 1)
        values = np.empty(len(order))
        start = 0
        while start < len(order):
            stop = int(np.searchsorted(latest, start, side='right'))
            values[start:stop] = pysiglib.sig_kernel(
                padded(long[start:stop]),
                padded(short[start:stop]),
                method='polynomial',
                order=SOLVER_ORDER,
            ).cpu()
            start = stop
        unsorted = np.empty(len(order))
        unsorted[order] = values
        return unsorted


def _distinct(offsets: np.ndarray, columns: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Find the distinct suffixes among runs of equal-length columns.

    Args:
        offsets: `[S + 1]` row where each suffix starts, then the past-the-end row.
        columns: `[E]` arrays whose rows together make up the suffixes.

    Returns:
        tuple[np.ndarray, np.ndarray]: `[D]` the first suffix of each distinct one, in order of
        first occurrence, and `[S]` the distinct suffix of each suffix.
    """
    seen: dict[bytes, int] = {}
    keys = (
        b''.join(column[start:stop].tobytes() for column in columns)
        for start, stop in itertools.pairwise(offsets.tolist())
    )
    index = np.fromiter((seen.setdefault(key, len(seen)) for key in keys), np.int64)
    # Distinct suffixes are numbered in order of first occurrence, so sorting keeps that order.
    _, first = np.unique(index, return_index=True)
    return first, index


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


def _accumulate_counts(
    counts: np.ndarray,
    codes: np.ndarray,
    rows: np.ndarray,
    paths: np.ndarray,
    offsets: np.ndarray,
) -> None:
    """Write how often each activity has occurred at every point of every path, in place.

    Args:
        counts: `[N, alphabet]` zeros, overwritten with each path's running activity counts, zero
            at its origin.
        codes: `[E]` the activity of each step.
        rows: `[E]` the point each step reaches.
        paths: `[E]` the path of each step.
        offsets: `[D + 1]` point where each path starts, at its origin, then the past-the-end
            point.
    """
    num_paths, alphabet = len(offsets) - 1, counts.shape[1]
    counts[rows, codes] = 1.0
    # Each origin takes back the previous path's totals, so one running sum over every path
    # restarts at zero on each. The counts are integers, so every sum is exact.
    totals = np.bincount(paths * alphabet + codes, minlength=num_paths * alphabet)
    counts[offsets[1:-1]] = -totals.reshape(num_paths, alphabet)[:-1]
    np.cumsum(counts, axis=0, out=counts)
