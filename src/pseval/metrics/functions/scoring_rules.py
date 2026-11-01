import numpy as np


def fair_brier(draws: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Return the fair Brier score of each binary event, `(p - y)^2 - p (1 - p) / (K - 1)`, where
    `p` is the share of draws in which it occurs. It equals the fair energy score under the 0/1
    distance.

    Args:
        draws: `[K, E]` whether each event occurs in each of at least two draws.
        observed: `[E]` whether each event occurs in the observation.

    Returns:
        `[E]` the score of each event.
    """
    share = draws.mean(axis=0)  # [E]
    return (share - observed) ** 2 - share * (1.0 - share) / (len(draws) - 1.0)


def crps(draws: np.ndarray, observed: float) -> float:
    """Return the fair CRPS of scalar draws, `mean_i |x_i - y| - 1/2 mean_{i!=j} |x_i - x_j|`.

    It is summed over the gaps between sorted draws with nonnegative weights, never as that
    difference, which cancels catastrophically when a few draws are orders of magnitude larger
    than the rest.

    Args:
        draws: `[K]` at least two draws.
        observed: The observation, in the units of the draws.
    """
    draw_count = len(draws)
    ordered = np.sort(draws)  # [K]
    lower, upper = ordered[:-1], ordered[1:]  # [K - 1]
    below_observed = np.clip(np.minimum(upper, observed) - lower, 0.0, None)  # [K - 1]
    above_observed = np.clip(upper - np.maximum(lower, observed), 0.0, None)  # [K - 1]
    # Number of draws at or below each gap between consecutive sorted draws.
    at_or_below = np.arange(1, draw_count, dtype=np.float64)  # [K - 1]
    at_or_above = draw_count - at_or_below
    between = (
        at_or_below * (at_or_below - 1.0) * below_observed
        + at_or_above * (at_or_above - 1.0) * above_observed
    ).sum() / (draw_count * (draw_count - 1.0))
    outside = max(ordered[0] - observed, 0.0) + max(observed - ordered[-1], 0.0)
    return float(between + outside)


def crps_spread(draws: np.ndarray) -> float:
    """Return the spread term of the CRPS, `1/2 mean_{i!=j} |x_i - x_j|`.

    Like `crps`, it is summed over the gaps between sorted draws with nonnegative weights.

    Args:
        draws: `[K]` at least two draws.
    """
    draw_count = len(draws)
    gaps = np.diff(np.sort(draws))  # [K - 1]
    # Each gap separates the draws at or below it from those above it.
    at_or_below = np.arange(1, draw_count, dtype=np.float64)  # [K - 1]
    pair_sum = float((at_or_below * (draw_count - at_or_below) * gaps).sum())
    return pair_sum / (draw_count * (draw_count - 1.0))


def randomized_pit(draws: np.ndarray, observed: float, *, noise: float) -> float:
    """Return the randomized PIT of the observation, `(#{x_i < y} + V (#{x_i = y} + 1)) / (K + 1)`.

    The noise `V` spreads the observation uniformly among its ties, so the value is uniform on
    [0, 1] for a calibrated forecast even when draws and observation are discrete.

    Args:
        draws: `[K]` draws.
        observed: The observation, in the units of the draws.
        noise: `V`, uniform on [0, 1].
    """
    below = float((draws < observed).sum())
    ties = float((draws == observed).sum())
    return (below + noise * (ties + 1.0)) / (len(draws) + 1.0)


def kernel_score(kernels_between: np.ndarray, kernels_to_observed: np.ndarray) -> float:
    """Return the fair kernel score, `1/2 mean_{i!=j} k(x_i, x_j) - mean_i k(x_i, y) + 1/2`.

    The constant makes the score of draws all equal to the observation zero under a normalized
    kernel. It equals `1 - mean_i k(x_i, y)` minus `kernel_spread`.

    Args:
        kernels_between: `[K, K]` kernel between each pair of at least two draws, one on the
            diagonal.
        kernels_to_observed: `[K]` kernel between each draw and the observation.
    """
    return 1.0 - float(kernels_to_observed.mean()) - kernel_spread(kernels_between)


def kernel_spread(kernels_between: np.ndarray) -> float:
    """Return the spread term of the fair kernel score, `1/2 (1 - mean_{i!=j} k(x_i, x_j))`.

    Args:
        kernels_between: `[K, K]` normalized kernel between each pair of at least two draws, one
            on the diagonal.
    """
    draws = len(kernels_between)
    pair_sum = float(kernels_between.sum()) - float(kernels_between.trace())
    return 0.5 * (1.0 - pair_sum / (draws * (draws - 1.0)))
