import itertools
import math

import numpy as np

# A ragged array stores many runs of rows of varying length, one after another, in one flat array.
# Its offsets give each run's bounds: run `i` of `values` is `values[offsets[i]:offsets[i + 1]]`,
# so offsets are `[runs + 1]` int64, start at 0, never decrease, and end at `len(values)`.


def offsets(lengths: np.ndarray) -> np.ndarray:
    """The offsets of runs with the given lengths.

    Args:
        lengths: `[N]` how many rows each run holds.

    Returns:
        np.ndarray: `[N + 1]` int64 row where each run starts, then the past-the-end row.
    """
    return np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths, dtype=np.int64)])


def ids(offsets: np.ndarray) -> np.ndarray:
    """The run each row belongs to.

    Args:
        offsets: `[N + 1]` the runs' offsets.

    Returns:
        np.ndarray: `[offsets[-1]]` int64 index of each row's run.
    """
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


def positions(offsets: np.ndarray) -> np.ndarray:
    """The position of each row within its run.

    Args:
        offsets: `[N + 1]` the runs' offsets.

    Returns:
        np.ndarray: `[offsets[-1]]` int64 position of each row, 0 at the start of its run.
    """
    return np.arange(offsets[-1]) - np.repeat(offsets[:-1], np.diff(offsets))


def gather(starts: np.ndarray, stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gather many `[start, stop)` row ranges into one ragged array, one range after another.

    Args:
        starts: `[N]` the first row of each range.
        stops: `[N]` the past-the-end row of each range, at least its start.

    Returns:
        tuple[np.ndarray, np.ndarray]: `(rows, offsets)`: the `[sum(stops - starts)]` int64 rows
        that gather the ranges, and the `[N + 1]` offsets of the gathered ranges.
    """
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(stops, dtype=np.int64) - starts
    gathered = offsets(lengths)
    return np.repeat(starts, lengths) + positions(gathered), gathered


def exact_sums(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The sum of each run, exactly rounded, so its rows' order never changes it.

    Args:
        values: `[E]` the values of every run.
        offsets: `[N + 1]` the runs' offsets.

    Returns:
        np.ndarray: `[N]` float64 sum of each run, zero for an empty one.
    """
    rows = values.tolist()
    bounds = itertools.pairwise(offsets.tolist())
    sums = (math.fsum(rows[start:stop]) for start, stop in bounds)
    return np.fromiter(sums, np.float64, len(offsets) - 1)
