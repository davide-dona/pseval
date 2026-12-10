from pseval.metrics import _scoring_rules as scoring_rules
from pseval.metrics._signature import gram


def kernel_score(kernels: gram.Kernels) -> float:
    """Return the fair kernel score of a prefix's samples against its observed suffix.

    Args:
        kernels: The normalized kernels of the prefix's samples.

    Returns:
        float: The fair kernel score, zero when every sample equals the observed suffix.
    """
    return scoring_rules.kernel_score(
        between_samples=kernels.between_samples, to_observed=kernels.to_observed
    )


def kernel_spread(kernels: gram.Kernels) -> float:
    """Return the spread term of the fair kernel score of a prefix's samples.

    Args:
        kernels: The normalized kernels of the prefix's samples.

    Returns:
        float: The spread term, in [0, 1/2].
    """
    return scoring_rules.kernel_spread(kernels.between_samples)
