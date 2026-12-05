import dataclasses
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from pseval import _ragged as ragged

# Factor applied to every path, so an activity step has length 1/2. Scaling a path by `s` scales
# signature level `m` by `s**m`, so it sets which levels dominate the kernel: at 1/2, swapping two
# adjacent activities keeps the normalized kernel near 0.95, while unrelated suffixes fall
# towards 0 as they grow.
PATH_SCALE = 0.5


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


@dataclasses.dataclass(frozen=True, eq=False)
class SuffixPaths:
    """The same suffixes embedded as paths two ways.

    Attributes:
        joint: Each suffix as a path of its times and activity counts.
        activity: Each suffix as a path of its activity counts alone.
    """

    joint: Paths
    activity: Paths


class _Events(NamedTuple):
    """The events of chosen suffixes, gathered one suffix after another.

    Attributes:
        rows: `[E]` int64 row of each event among the events of every suffix.
        offsets: `[D + 1]` int64 event where each chosen suffix starts, then the past-the-end
            event.
        path: `[E]` int64 chosen suffix each event belongs to.
        position: `[E]` int64 position of each event in its suffix.
    """

    rows: np.ndarray
    offsets: np.ndarray
    path: np.ndarray
    position: np.ndarray


@dataclasses.dataclass(frozen=True)
class PathEmbedding:
    """Embedding of suffixes as paths of their times and activity counts, for the signature
    kernel.

    A suffix is embedded as a path through `PATH_SCALE * [tau, counts]`: `tau` accumulates
    `time_scale * log1p(minutes)` over its inter-event times, and `counts` holds the cumulative
    occurrences of each activity, one axis per vocabulary entry. Each event first advances `tau`,
    then steps its activity count. An activity path drops the waits: it is the counting path alone,
    with a zero time axis that the linear static kernel ignores, so both embeddings share solver
    calls. The time scale is fitted on the train split.

    Attributes:
        time_scale: Factor on each `log1p` of an inter-event time in minutes.
        alphabet: Number of activity axes, the vocabulary size.
    """

    time_scale: float
    alphabet: int

    def embed(self, codes: np.ndarray, minutes: np.ndarray, offsets: np.ndarray) -> SuffixPaths:
        """Embed suffixes as paths of their times and activity counts, and of their activity
        counts alone.

        Args:
            codes: `[E]` vocabulary code of each event of every suffix, each in `[0, alphabet)`.
            minutes: `[E]` nonnegative minutes before each event.
            offsets: `[S + 1]` event where each suffix starts, then the past-the-end event.

        Returns:
            SuffixPaths: The suffixes as joint paths and as activity paths.
        """
        # Float64, so each suffix is keyed by the bit patterns of its minutes' float64 values.
        minutes = np.asarray(minutes, dtype=np.float64)
        joint_first, joint_index = _distinct(
            offsets=offsets, columns=[codes, minutes.view(np.int64)]
        )
        joint = _gather(offsets=offsets, first=joint_first)
        # Equal suffixes have equal activities, so only one suffix of each joint path is compared.
        activity_first, representative_index = _distinct(
            offsets=joint.offsets, columns=[codes[joint.rows]]
        )
        activity = _gather(offsets=offsets, first=joint_first[activity_first])
        return SuffixPaths(
            joint=self._joint_paths(events=joint, codes=codes, minutes=minutes, index=joint_index),
            activity=self._activity_paths(
                events=activity, codes=codes, index=representative_index[joint_index]
            ),
        )

    def _joint_paths(
        self, events: _Events, codes: np.ndarray, minutes: np.ndarray, index: np.ndarray
    ) -> Paths:
        """Embed distinct suffixes as paths of their times and activity counts.

        Args:
            events: The events of each distinct suffix.
            codes: `[E]` vocabulary code of each event of every suffix.
            minutes: `[E]` float64 minutes before each event.
            index: `[S]` distinct suffix of each embedded suffix.

        Returns:
            Paths: Each distinct suffix of `L` events as `[2L + 1, 1 + alphabet]` points scaled by
            `PATH_SCALE`: the origin, then for each event its point after the time step and its
            point after the activity step.
        """
        codes, minutes, lengths = codes[events.rows], minutes[events.rows], np.diff(events.offsets)
        # Summed along padded rows, each suffix's times add up exactly as on their own.
        steps = np.zeros((len(lengths), lengths.max(initial=0)))
        steps[events.path, events.position] = np.log1p(minutes)
        tau = self.time_scale * np.cumsum(steps, axis=1)[events.path, events.position]  # [E]
        point_offsets = ragged.offsets(2 * lengths + 1)
        time_rows = point_offsets[events.path] + 1 + 2 * events.position  # [E] after the time step
        # Column-major, so the counts accumulate along contiguous memory.
        points = np.zeros((point_offsets[-1], 1 + self.alphabet), order='F')
        points[time_rows, 0] = tau
        points[time_rows + 1, 0] = tau
        _accumulate_counts(
            counts=points[:, 1:],
            codes=codes,
            rows=time_rows + 1,
            paths=events.path,
            offsets=point_offsets,
        )
        points *= PATH_SCALE
        return Paths(points=points, offsets=point_offsets, index=index)

    def _activity_paths(self, events: _Events, codes: np.ndarray, index: np.ndarray) -> Paths:
        """Embed distinct activity sequences as paths of their activity counts alone.

        Args:
            events: The events of each distinct activity sequence.
            codes: `[E]` vocabulary code of each event of every suffix.
            index: `[S]` distinct activity sequence of each embedded suffix.

        Returns:
            Paths: Each distinct activity sequence of `L` events as `[L + 1, 1 + alphabet]`
            points scaled by `PATH_SCALE`: the origin, then the point after each activity step,
            all with a zero time coordinate.
        """
        point_offsets = ragged.offsets(np.diff(events.offsets) + 1)
        # Column-major, so the counts accumulate along contiguous memory.
        points = np.zeros((point_offsets[-1], 1 + self.alphabet), order='F')
        _accumulate_counts(
            counts=points[:, 1:],
            codes=codes[events.rows],
            rows=point_offsets[events.path] + 1 + events.position,
            paths=events.path,
            offsets=point_offsets,
        )
        points *= PATH_SCALE
        return Paths(points=points, offsets=point_offsets, index=index)


def _gather(offsets: np.ndarray, first: np.ndarray) -> _Events:
    """Gather the events of chosen suffixes.

    Args:
        offsets: `[S + 1]` event where each suffix starts, then the past-the-end event.
        first: `[D]` the suffixes to gather, in order.

    Returns:
        _Events: The events of each chosen suffix, one suffix after another.
    """
    rows, event_offsets = ragged.gather(starts=offsets[:-1][first], stops=offsets[1:][first])
    return _Events(
        rows=rows,
        offsets=event_offsets,
        path=ragged.ids(event_offsets),
        position=ragged.positions(event_offsets),
    )


def _distinct(offsets: np.ndarray, columns: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Find the distinct suffixes, those that differ in length or in a column at some event.

    Args:
        offsets: `[S + 1]` event where each suffix starts, then the past-the-end event.
        columns: `[E]` int64 arrays whose values at each event together make up the suffixes.

    Returns:
        tuple[np.ndarray, np.ndarray]: `[D]` the first suffix of each distinct one, and `[S]` the
        distinct suffix of each suffix.
    """
    lengths = np.diff(offsets)
    index = np.empty(len(lengths), dtype=np.int64)
    firsts = [np.zeros(0, dtype=np.int64)]
    num_distinct = 0
    # Suffixes of different lengths always differ, so each length is deduplicated on its own,
    # without padding.
    for length in np.unique(lengths).tolist():
        members = np.flatnonzero(lengths == length)  # [M]
        rows = offsets[:-1][members, None] + np.arange(length)  # [M, L]
        # Led by the length, so the key of an empty suffix still holds a value.
        keys = np.column_stack([lengths[members], *(column[rows] for column in columns)])
        # [M, 1 + C * L] -> [M], each key row as one opaque value, so rows sort and compare as
        # raw bytes.
        keys = keys.view(np.dtype((np.void, keys.shape[1] * keys.itemsize))).ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        index[members] = num_distinct + inverse
        firsts.append(members[first])
        num_distinct += len(first)
    return np.concatenate(firsts), index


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
