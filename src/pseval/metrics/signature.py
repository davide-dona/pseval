from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
import pysiglib
import torch

from pseval.data import Suffix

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


@dataclass(frozen=True)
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

    def embed(self, suffix: Suffix, *, axes: Mapping[str, int]) -> np.ndarray:
        """Embed one suffix as path points, each activity on its axis in `axes`.

        Returns:
            Points shaped `[2L + 1, 1 + alphabet]`, float64.
        """
        return embed(
            np.fromiter(map(axes.__getitem__, suffix.activities), np.int64, len(suffix)),
            suffix.inter_event_time_minutes,
            time_scale=self.time_scale,
            alphabet=self.alphabet,
        )

    def embed_activities(self, suffix: Suffix, *, axes: Mapping[str, int]) -> np.ndarray:
        """Embed the activities of one suffix as path points, each activity on its axis in `axes`.

        Returns:
            Points shaped `[L + 1, 1 + alphabet]`, float64.
        """
        return embed_activities(
            np.fromiter(map(axes.__getitem__, suffix.activities), np.int64, len(suffix)),
            alphabet=self.alphabet,
        )

    def grams(self, groups: Sequence[Sequence[np.ndarray]]) -> list[np.ndarray]:
        """Return the normalized kernel matrix of each group of paths, solved in one batch.

        Identical paths within a group are solved once.

        Args:
            groups: Paths as `[N, 1 + alphabet]` points, all with the same width.

        Returns:
            One symmetric `[P, P]` float64 matrix per group with a unit diagonal.

        Raises:
            OverflowError: If a kernel exceeds the float64 range, which takes a path whose waits
                last many years each.
        """
        paths: list[np.ndarray] = []
        layouts: list[tuple[np.ndarray, int]] = []
        left: list[np.ndarray] = []
        right: list[np.ndarray] = []
        for group in groups:
            distinct: dict[bytes, int] = {}
            index = np.fromiter(
                (distinct.setdefault(points.tobytes(), i) for i, points in enumerate(group)),
                dtype=np.int64,
                count=len(group),
            )
            first = np.unique(index)
            remap = np.zeros(len(group), dtype=np.int64)
            remap[first] = np.arange(len(first))
            start = len(paths)
            paths.extend(group[i] for i in first)
            rows, columns = np.triu_indices(len(first))
            left.append(start + rows)
            right.append(start + columns)
            layouts.append((remap[index], len(first)))
        values = self._pairs(
            paths,
            np.concatenate([np.zeros(0, np.int64), *left]),
            np.concatenate([np.zeros(0, np.int64), *right]),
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
        return grams

    def _pairs(
        self, paths: Sequence[np.ndarray], left: np.ndarray, right: np.ndarray
    ) -> np.ndarray:
        """Return the unnormalized signature kernel of each pair of paths.

        Pairs are solved in chunks of similar grid size, each padded by repeating its paths'
        last points, which adds zero increments and leaves the kernel unchanged.

        Args:
            paths: Path points shaped `[N, 1 + alphabet]`, all with the same width.
            left: `[P]` indices into `paths` of each pair's first path.
            right: `[P]` indices into `paths` of each pair's second path.

        Returns:
            `[P]` float64 kernel values in pair order.
        """
        sizes = np.fromiter(map(len, paths), np.int64, len(paths))
        starts = np.cumsum(sizes) - sizes
        points = torch.from_numpy(np.concatenate(paths)).to(_DEVICE, torch.float64)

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


def embed(axes: np.ndarray, minutes: np.ndarray, *, time_scale: float, alphabet: int) -> np.ndarray:
    """Embed one suffix as the points of its time and activity counting path.

    Args:
        axes: `[L]` activity axis of each event, in `[0, alphabet)`.
        minutes: `[L]` nonnegative inter-event minutes before each event.
        time_scale: Factor applied to `log1p` of each inter-event minute.
        alphabet: Number of activity axes.

    Returns:
        `[2L + 1, 1 + alphabet]` float64 points scaled by `PATH_SCALE`: the origin, then for each
        event its point after the time step and its point after the activity step.
    """
    length = len(axes)
    tau = time_scale * np.cumsum(np.log1p(np.asarray(minutes, dtype=np.float64)))  # [L]
    counts = _counts(axes, alphabet=alphabet)  # [L + 1, A]
    points = np.zeros((2 * length + 1, 1 + alphabet))
    points[1::2, 0] = tau
    points[2::2, 0] = tau
    points[1::2, 1:] = counts[:-1]
    points[2::2, 1:] = counts[1:]
    return PATH_SCALE * points


def embed_activities(axes: np.ndarray, *, alphabet: int) -> np.ndarray:
    """Embed the activities of one suffix as the points of its counting path.

    Args:
        axes: `[L]` activity axis of each event, in `[0, alphabet)`.
        alphabet: Number of activity axes.

    Returns:
        `[L + 1, 1 + alphabet]` float64 points scaled by `PATH_SCALE`: the origin, then the point
        after each activity step, all with a zero time coordinate.
    """
    points = np.zeros((len(axes) + 1, 1 + alphabet))
    points[:, 1:] = _counts(axes, alphabet=alphabet)
    return PATH_SCALE * points


def _counts(axes: np.ndarray, *, alphabet: int) -> np.ndarray:
    """`[L + 1, alphabet]` cumulative occurrences of each activity, from zero before the first."""
    length = len(axes)
    counts = np.zeros((length + 1, alphabet))
    counts[np.arange(1, length + 1), axes] = 1.0
    return np.cumsum(counts, axis=0)
