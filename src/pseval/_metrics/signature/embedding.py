import numpy as np

# Factor applied to every path, so an activity step has length 1/2. Scaling a path by `s` scales
# signature level `m` by `s**m`, so it sets which levels dominate the kernel: at 1/2, swapping two
# adjacent activities keeps the normalized kernel near 0.95, while unrelated suffixes fall
# towards 0 as they grow.
_PATH_SCALE = 0.5


def joint_path(
    codes: np.ndarray, minutes: np.ndarray, *, time_scale: float, alphabet: int
) -> np.ndarray:
    """Embed a suffix as a path of its times and activity counts.

    The path runs through `_PATH_SCALE * [tau, counts]`: `tau` accumulates
    `time_scale * log1p(minutes)` over the inter-event times, and `counts` holds the cumulative
    occurrences of each activity, one axis per vocabulary entry. Each event first advances `tau`,
    then steps its activity count.

    Args:
        codes: `[L]` int64 vocabulary code of each event, in `[0, alphabet)`.
        minutes: `[L]` float64 non-negative minutes before each event.
        time_scale: Factor on each `log1p` of an inter-event time in minutes, fitted on train.
        alphabet: Number of activity axes, the vocabulary size.

    Returns:
        np.ndarray: `[2L + 1, 1 + alphabet]` float64 points: the origin, then for each event its
        point after the time step and its point after the activity step.
    """
    length = len(codes)
    tau = time_scale * np.cumsum(np.log1p(minutes))  # [L]
    points = np.zeros((2 * length + 1, 1 + alphabet))
    points[1::2, 0] = tau
    points[2::2, 0] = tau
    points[2 + 2 * np.arange(length), 1 + codes] = 1.0
    # The counts are integers, so every running sum is exact.
    np.cumsum(points[:, 1:], axis=0, out=points[:, 1:])
    points *= _PATH_SCALE
    return points


def activity_path(codes: np.ndarray, *, alphabet: int) -> np.ndarray:
    """Embed a suffix as a path of its activity counts alone, `_PATH_SCALE * counts`.

    Args:
        codes: `[L]` int64 vocabulary code of each event, in `[0, alphabet)`.
        alphabet: Number of activity axes, the vocabulary size.

    Returns:
        np.ndarray: `[L + 1, alphabet]` float64 points: the origin, then the point after each
        activity step.
    """
    length = len(codes)
    points = np.zeros((length + 1, alphabet))
    points[1 + np.arange(length), codes] = 1.0
    np.cumsum(points, axis=0, out=points)
    points *= _PATH_SCALE
    return points
