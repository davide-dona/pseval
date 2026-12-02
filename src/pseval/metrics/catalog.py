from pseval.metrics import inputs as inputs_lib
from pseval.metrics.definitions import (
    activity,
    conformance,
    joint,
    remaining_time,
    suffix_length,
    support,
)

# Every metric family, in scores file column order. Scoring rules are fair, each spread is the
# spread term of its score, zero when every sample is alike, and truth quantiles are randomized
# PITs of the observed value among the samples.
FAMILIES = (
    joint.FAMILY,
    activity.FAMILY,
    suffix_length.FAMILY,
    remaining_time.FAMILY,
    conformance.FAMILY,
    support.FAMILY,
)

# Every metric name, in scores file column order.
METRIC_NAMES = tuple(metric.name for family in FAMILIES for metric in family.metrics)

# The proper scoring rules models are ranked on, lower is better, in `METRIC_NAMES` order.
PROPER_METRIC_NAMES = tuple(
    metric.name for family in FAMILIES for metric in family.metrics if metric.proper
)


def score_prefix(inputs: inputs_lib.MetricInputs) -> list[float]:
    """Compute every metric of one prefix.

    Args:
        inputs: The prefix's metric inputs.

    Returns:
        list[float]: One value per metric, in `METRIC_NAMES` order.
    """
    return [value for family in FAMILIES for value in family.values(inputs)]
