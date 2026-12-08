import dataclasses
from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple

import numpy as np

# Factor applied to every path, so an activity step has length 1/2. Scaling a path by `s` scales
# signature level `m` by `s**m`, so it sets which levels dominate the kernel: at 1/2, swapping two
# adjacent activities keeps the normalized kernel near 0.95, while unrelated suffixes fall
# towards 0 as they grow.
PATH_SCALE = 0.5


class CodedSuffix(NamedTuple):
    """A suffix with its activities coded by the vocabulary.

    Attributes:
        codes: `[L]` int64 vocabulary code of each event.
        minutes: `[L]` float64 non-negative minutes before each event.
    """

    codes: np.ndarray
    minutes: np.ndarray


class CodedPairing(NamedTuple):
    """A prefix's samples and its observed suffix, coded by the vocabulary.

    Attributes:
        samples: The model's `K` samples.
        observed: The suffix the log holds after the prefix.
    """

    samples: Sequence[CodedSuffix]
    observed: CodedSuffix


class PathPairing(NamedTuple):
    """Where a prefix's samples and its observed suffix are in a table of distinct paths.

    Attributes:
        samples: `[K]` int64 distinct path of each sample.
        observed: The distinct path of the observed suffix.
    """

    samples: np.ndarray
    observed: int


@dataclasses.dataclass(frozen=True, eq=False)
class Paths:
    """Pairings of suffixes embedded as paths, each distinct suffix embedded once.

    Attributes:
        points: The `[N, 1 + alphabet]` float64 points of each distinct path.
        pairings: The distinct paths of each pairing's samples and observed suffix.
    """

    points: list[np.ndarray]
    pairings: list[PathPairing]


@dataclasses.dataclass(frozen=True, eq=False)
class SuffixPaths:
    """The same suffixes embedded as paths two ways.

    Attributes:
        joint: Each suffix as a path of its times and activity counts.
        activity: Each suffix as a path of its activity counts alone.
    """

    joint: Paths
    activity: Paths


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

    def embed(self, pairings: Sequence[CodedPairing]) -> SuffixPaths:
        """Embed the suffixes of each pairing as paths of their times and activity counts, and of
        their activity counts alone.

        Args:
            pairings: The samples and observed suffix of each prefix, every code in
                `[0, alphabet)`.

        Returns:
            SuffixPaths: The suffixes as joint paths and as activity paths.
        """
        joint = _distinct(
            pairings=pairings,
            key=lambda suffix: (suffix.codes.tobytes(), suffix.minutes.tobytes()),
            embed=self._joint_path,
        )
        activity = _distinct(
            pairings=pairings,
            key=lambda suffix: suffix.codes.tobytes(),
            embed=self._activity_path,
        )
        return SuffixPaths(joint=joint, activity=activity)

    def _joint_path(self, suffix: CodedSuffix) -> np.ndarray:
        """Embed a suffix as a path of its times and activity counts.

        Returns:
            np.ndarray: For a suffix of `L` events, `[2L + 1, 1 + alphabet]` points scaled by
            `PATH_SCALE`: the origin, then for each event its point after the time step and its
            point after the activity step.
        """
        length = len(suffix.codes)
        tau = self.time_scale * np.cumsum(np.log1p(suffix.minutes))  # [L]
        points = np.zeros((2 * length + 1, 1 + self.alphabet))
        points[1::2, 0] = tau
        points[2::2, 0] = tau
        points[2 + 2 * np.arange(length), 1 + suffix.codes] = 1.0
        # The counts are integers, so every running sum is exact.
        np.cumsum(points[:, 1:], axis=0, out=points[:, 1:])
        points *= PATH_SCALE
        return points

    def _activity_path(self, suffix: CodedSuffix) -> np.ndarray:
        """Embed a suffix as a path of its activity counts alone.

        Returns:
            np.ndarray: For a suffix of `L` events, `[L + 1, 1 + alphabet]` points scaled by
            `PATH_SCALE`: the origin, then the point after each activity step, all with a zero
            time coordinate.
        """
        length = len(suffix.codes)
        points = np.zeros((length + 1, 1 + self.alphabet))
        points[1 + np.arange(length), 1 + suffix.codes] = 1.0
        np.cumsum(points[:, 1:], axis=0, out=points[:, 1:])
        points *= PATH_SCALE
        return points


def _distinct(
    pairings: Sequence[CodedPairing],
    key: Callable[[CodedSuffix], Hashable],
    embed: Callable[[CodedSuffix], np.ndarray],
) -> Paths:
    """Embed every distinct suffix of the pairings once.

    Args:
        pairings: The samples and observed suffix of each prefix.
        key: The value two suffixes share exactly when they embed as the same path.
        embed: Embeds one suffix as a path.

    Returns:
        Paths: The path of each distinct suffix, in order of first occurrence, and the distinct
        paths of each pairing.
    """
    positions: dict[Hashable, int] = {}
    points: list[np.ndarray] = []

    def position(suffix: CodedSuffix) -> int:
        suffix_key = key(suffix)
        if suffix_key not in positions:
            positions[suffix_key] = len(points)
            points.append(embed(suffix))
        return positions[suffix_key]

    path_pairings = [
        PathPairing(
            samples=np.fromiter(map(position, pairing.samples), np.int64, len(pairing.samples)),
            observed=position(pairing.observed),
        )
        for pairing in pairings
    ]
    return Paths(points=points, pairings=path_pairings)
