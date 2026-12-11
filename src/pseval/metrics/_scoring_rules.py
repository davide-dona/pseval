import zlib

import numpy as np

from pseval._log import log as log_lib

# Seeds the uniform that breaks PIT ties, together with the prefix.
PIT_SEED = 42


def crps(samples: np.ndarray, observed: float) -> float:
    """Return the fair CRPS of scalar samples, `mean_i |x_i - y| - 1/2 mean_{i!=j} |x_i - x_j|`.

    It equals the mean distance to the observation minus `crps_spread`.

    Args:
        samples: `[K]` at least two samples.
        observed: The observation, in the units of the samples.
    """
    return float(np.abs(samples - observed).mean()) - crps_spread(samples)


def crps_spread(samples: np.ndarray) -> float:
    """Return the spread term of the fair CRPS, `1/2 mean_{i!=j} |x_i - x_j|`.

    Args:
        samples: `[K]` at least two samples.
    """
    num_samples = len(samples)
    # The diagonal is zero, so the full sum is the sum over pairs i != j.
    pair_sum = float(np.abs(samples[:, None] - samples[None, :]).sum())
    return 0.5 * pair_sum / (num_samples * (num_samples - 1.0))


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


def pit_noise(prefix_ref: log_lib.PrefixRef) -> float:
    """Return the uniform in [0, 1) that breaks one prefix's PIT ties, seeded by the prefix alone.

    Args:
        prefix_ref: The prefix whose observation the PIT places.
    """
    seed = (PIT_SEED, zlib.crc32(prefix_ref.case_id.encode()), prefix_ref.length)
    return float(np.random.default_rng(seed).random())


def scalar_scores(
    samples: np.ndarray, observed: float, prefix_ref: log_lib.PrefixRef
) -> tuple[float, float, float]:
    """Return the fair CRPS, its spread term, and the randomized PIT of one prefix's scalar samples.

    Args:
        samples: `[K]` at least two samples.
        observed: The observation, in the units of the samples.
        prefix_ref: The prefix the samples continue, which seeds the PIT's tie-breaking noise.

    Returns:
        tuple[float, float, float]: `crps`, `crps_spread`, and `randomized_pit`, in that order.
    """
    return (
        crps(samples=samples, observed=observed),
        crps_spread(samples),
        randomized_pit(samples=samples, observed=observed, noise=pit_noise(prefix_ref)),
    )


def kernel_score(between_samples: np.ndarray, to_observed: np.ndarray) -> float:
    """Return the fair kernel score, `1/2 mean_{i!=j} k(x_i, x_j) - mean_i k(x_i, y) + 1/2`.

    The constant makes the score of samples all equal to the observation zero under a normalized
    kernel. It equals `1 - mean_i k(x_i, y)` minus `kernel_spread`.

    Args:
        between_samples: `[K, K]` kernel between each pair of at least two samples, one on the
            diagonal.
        to_observed: `[K]` kernel between each sample and the observation.
    """
    return 1.0 - float(to_observed.mean()) - kernel_spread(between_samples)


def kernel_spread(between_samples: np.ndarray) -> float:
    """Return the spread term of the fair kernel score, `1/2 (1 - mean_{i!=j} k(x_i, x_j))`.

    Args:
        between_samples: `[K, K]` normalized kernel between each pair of at least two samples, one
            on the diagonal.
    """
    num_samples = len(between_samples)
    pair_sum = float(between_samples.sum()) - float(between_samples.trace())
    return 0.5 * (1.0 - pair_sum / (num_samples * (num_samples - 1.0)))
