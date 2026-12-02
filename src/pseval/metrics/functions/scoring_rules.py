import numpy as np


def fair_brier(samples: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Return the fair Brier score of each binary event, `(p - y)^2 - p (1 - p) / (K - 1)`, where
    `p` is the share of samples in which it occurs. It equals the fair energy score under the 0/1
    distance.

    Args:
        samples: `[K, E]` whether each event occurs in each of at least two samples.
        observed: `[E]` whether each event occurs in the observation.

    Returns:
        `[E]` the score of each event.
    """
    share = samples.mean(axis=0)  # [E]
    return (share - observed) ** 2 - share * (1.0 - share) / (len(samples) - 1.0)


def crps(samples: np.ndarray, observed: float) -> float:
    """Return the fair CRPS of scalar samples, `mean_i |x_i - y| - 1/2 mean_{i!=j} |x_i - x_j|`.

    It is summed over the gaps between sorted samples with nonnegative weights, never as that
    difference, which cancels catastrophically when a few samples are orders of magnitude larger
    than the rest.

    Args:
        samples: `[K]` at least two samples.
        observed: The observation, in the units of the samples.
    """
    num_samples = len(samples)
    ordered = np.sort(samples)  # [K]
    lower, upper = ordered[:-1], ordered[1:]  # [K - 1]
    below_observed = np.clip(np.minimum(upper, observed) - lower, 0.0, None)  # [K - 1]
    above_observed = np.clip(upper - np.maximum(lower, observed), 0.0, None)  # [K - 1]
    # Number of samples at or below each gap between consecutive sorted samples.
    at_or_below = np.arange(1, num_samples, dtype=np.float64)  # [K - 1]
    at_or_above = num_samples - at_or_below
    between = (
        at_or_below * (at_or_below - 1.0) * below_observed
        + at_or_above * (at_or_above - 1.0) * above_observed
    ).sum() / (num_samples * (num_samples - 1.0))
    outside = max(ordered[0] - observed, 0.0) + max(observed - ordered[-1], 0.0)
    return float(between + outside)


def crps_spread(samples: np.ndarray) -> float:
    """Return the spread term of the CRPS, `1/2 mean_{i!=j} |x_i - x_j|`.

    Like `crps`, it is summed over the gaps between sorted samples with nonnegative weights.

    Args:
        samples: `[K]` at least two samples.
    """
    num_samples = len(samples)
    gaps = np.diff(np.sort(samples))  # [K - 1]
    # Each gap separates the samples at or below it from those above it.
    at_or_below = np.arange(1, num_samples, dtype=np.float64)  # [K - 1]
    pair_sum = float((at_or_below * (num_samples - at_or_below) * gaps).sum())
    return pair_sum / (num_samples * (num_samples - 1.0))


def randomized_pit(samples: np.ndarray, observed: float, *, noise: float) -> float:
    """Return the randomized PIT of the observation, `(#{x_i < y} + V (#{x_i = y} + 1)) / (K + 1)`.

    The noise `V` spreads the observation uniformly among its ties, so the value is uniform on
    [0, 1] for a calibrated forecast even when samples and observation are discrete.

    Args:
        samples: `[K]` samples.
        observed: The observation, in the units of the samples.
        noise: `V`, uniform on [0, 1].
    """
    below = float((samples < observed).sum())
    ties = float((samples == observed).sum())
    return (below + noise * (ties + 1.0)) / (len(samples) + 1.0)


def kernel_score(kernels_between: np.ndarray, kernels_to_observed: np.ndarray) -> float:
    """Return the fair kernel score, `1/2 mean_{i!=j} k(x_i, x_j) - mean_i k(x_i, y) + 1/2`.

    The constant makes the score of samples all equal to the observation zero under a normalized
    kernel. It equals `1 - mean_i k(x_i, y)` minus `kernel_spread`.

    Args:
        kernels_between: `[K, K]` kernel between each pair of at least two samples, one on the
            diagonal.
        kernels_to_observed: `[K]` kernel between each sample and the observation.
    """
    return 1.0 - float(kernels_to_observed.mean()) - kernel_spread(kernels_between)


def kernel_spread(kernels_between: np.ndarray) -> float:
    """Return the spread term of the fair kernel score, `1/2 (1 - mean_{i!=j} k(x_i, x_j))`.

    Args:
        kernels_between: `[K, K]` normalized kernel between each pair of at least two samples, one
            on the diagonal.
    """
    num_samples = len(kernels_between)
    pair_sum = float(kernels_between.sum()) - float(kernels_between.trace())
    return 0.5 * (1.0 - pair_sum / (num_samples * (num_samples - 1.0)))
