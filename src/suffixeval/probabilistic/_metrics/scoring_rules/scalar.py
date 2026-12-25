import zlib

import numpy as np

from suffixeval._log import log as log_lib

# Seeds the uniform that breaks PIT ties, together with the prefix.
_PIT_SEED = 42


def scalar_scores(
    samples: np.ndarray, observed: float, prefix_ref: log_lib.PrefixRef
) -> tuple[float, float, float]:
    """Return the fair CRPS, its spread term, and the randomized PIT of one prefix's scalar samples.

    One sample is scored as a point forecast, whose CRPS is `|x - y|`.

    Args:
        samples: `[K]` at least one sample.
        observed: The observation, in the units of the samples.
        prefix_ref: The prefix the samples continue, which seeds the PIT's tie-breaking noise.

    Returns:
        tuple[float, float, float]: The CRPS, its spread, and the PIT, in that order.
    """
    spread = _crps_spread(samples)
    crps = float(np.abs(samples - observed).mean()) - spread
    pit = _randomized_pit(samples=samples, observed=observed, noise=_pit_noise(prefix_ref))
    return crps, spread, pit


def _crps_spread(samples: np.ndarray) -> float:
    """Return the spread term of the fair CRPS, `1/2 mean_{i!=j} |x_i - x_j|`, or zero for one
    sample, which is a point forecast.

    The fair CRPS, `mean_i |x_i - y| - 1/2 mean_{i!=j} |x_i - x_j|`, is the mean distance to the
    observation minus this term.

    Args:
        samples: `[K]` at least one sample.
    """
    num_samples = len(samples)
    # One sample has no pair i != j: it is a point mass, whose spread is zero.
    if num_samples == 1:
        return 0.0
    # The diagonal is zero, so the full sum is the sum over pairs i != j.
    pair_sum = float(np.abs(samples[:, None] - samples[None, :]).sum())
    return 0.5 * pair_sum / (num_samples * (num_samples - 1.0))


def _randomized_pit(samples: np.ndarray, observed: float, *, noise: float) -> float:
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


def _pit_noise(prefix_ref: log_lib.PrefixRef) -> float:
    """Return the uniform in [0, 1) that breaks one prefix's PIT ties, seeded by the prefix alone.

    Args:
        prefix_ref: The prefix whose observation the PIT places.
    """
    seed = (_PIT_SEED, zlib.crc32(prefix_ref.case_id.encode()), prefix_ref.length)
    return float(np.random.default_rng(seed).random())
