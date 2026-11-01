from dataclasses import Field, dataclass, field, fields
from typing import Self

from pseval.metrics.definitions.activity import activity
from pseval.metrics.definitions.conformance import conformance
from pseval.metrics.definitions.joint import joint
from pseval.metrics.definitions.remaining_time import remaining_time
from pseval.metrics.definitions.suffix_length import suffix_length
from pseval.metrics.definitions.support import support
from pseval.metrics.inputs import MetricInputs


def _family(name: str) -> Field:
    """Declare a `PrefixScores` field as a metric of the family `name`."""
    return field(metadata={'family': name})


@dataclass(frozen=True, slots=True)
class PrefixScores:
    """Every metric of one prefix. Field order is the scores column order, and each field names
    its family, the definition module that computes it.

    Scoring rules are fair, each spread is the spread term of its score, and truth quantiles are
    randomized PITs of the observed value among the draws.
    """

    signature_kernel_score: float = _family('joint')

    activity_kernel_score: float = _family('activity')
    # The spread term of the activity kernel score, zero when every draw is alike.
    activity_kernel_spread: float = _family('activity')

    suffix_length_crps: float = _family('suffix_length')
    suffix_length_crps_spread: float = _family('suffix_length')
    suffix_length_truth_quantile: float = _family('suffix_length')
    truncated_draw_rate: float = _family('suffix_length')

    remaining_time_crps_days: float = _family('remaining_time')
    remaining_time_crps_spread_days: float = _family('remaining_time')
    remaining_time_truth_quantile: float = _family('remaining_time')

    full_conformance_sample_rate: float = _family('conformance')
    full_conformance_observed: float = _family('conformance')
    # Mean fair Brier score of the completed trace witnessing each soft Declare rule.
    declare_support_brier: float = _family('support')

    @classmethod
    def of(cls, inputs: MetricInputs) -> Self:
        """Score one prefix."""
        return cls(
            **joint(inputs),
            **activity(inputs),
            **suffix_length(inputs),
            **remaining_time(inputs),
            **conformance(inputs),
            **support(inputs),
        )


METRIC_KEYS = tuple(metric.name for metric in fields(PrefixScores))

# Every metric key under its family, both in `METRIC_KEYS` order.
METRIC_FAMILIES = {
    family: tuple(
        metric.name for metric in fields(PrefixScores) if metric.metadata['family'] == family
    )
    for family in dict.fromkeys(metric.metadata['family'] for metric in fields(PrefixScores))
}

# The proper scoring rules, lower is better. Models are ranked on them.
PROPER_SCORES = (
    'signature_kernel_score',
    'activity_kernel_score',
    'suffix_length_crps',
    'remaining_time_crps_days',
    'declare_support_brier',
)
