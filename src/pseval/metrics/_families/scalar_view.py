import dataclasses

import numpy as np

from pseval.metrics import _scoring_rules as scoring_rules


@dataclasses.dataclass(frozen=True, eq=False)
class ScalarView:
    """One scalar quantity of each sample of a prefix, and of its observed suffix.

    Attributes:
        samples: `[K]` float64 the quantity of each sample.
        observed: The quantity of the observed suffix, in the units of `samples`.
        pit_noise: The uniform in [0, 1) that breaks the prefix's PIT ties.
    """

    samples: np.ndarray
    observed: float
    pit_noise: float


def crps(view: ScalarView) -> float:
    """Return the fair CRPS of the samples against the observation.

    Args:
        view: The prefix's samples and observation.

    Returns:
        float: The fair CRPS, in the units of the samples.
    """
    return scoring_rules.crps(samples=view.samples, observed=view.observed)


def crps_spread(view: ScalarView) -> float:
    """Return the spread term of the samples' fair CRPS.

    Args:
        view: The prefix's samples and observation.

    Returns:
        float: The spread term, in the units of the samples.
    """
    return scoring_rules.crps_spread(view.samples)


def truth_quantile(view: ScalarView) -> float:
    """Return the randomized PIT of the observation among the samples.

    Args:
        view: The prefix's samples and observation.

    Returns:
        float: The quantile of the observation, in [0, 1].
    """
    return scoring_rules.randomized_pit(
        samples=view.samples, observed=view.observed, noise=view.pit_noise
    )
