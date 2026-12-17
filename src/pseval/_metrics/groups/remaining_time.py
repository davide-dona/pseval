from collections.abc import Sequence

import numpy as np

from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._metrics.scoring_rules import scalar as scalar_rules

# The metrics of the remaining time group, in column order.
NAMES = ('remaining_time/crps_days', 'remaining_time/crps_spread_days', 'remaining_time/pit')

_MINUTES_PER_DAY = 1440.0


def values(scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix]) -> list[dict[str, float]]:
    """Return the fair CRPS of each prefix's sampled remaining times in days, its spread term,
    and the randomized PIT of the observed remaining time among them.

    Args:
        scored_prefixes: The scored prefixes, at least one.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(
            zip(
                NAMES,
                scalar_rules.scalar_scores(
                    samples=np.array(
                        [sample.inter_event_minutes.sum() for sample in scored_prefix.forecast]
                    )
                    / _MINUTES_PER_DAY,
                    observed=float(scored_prefix.observed.inter_event_minutes.sum())
                    / _MINUTES_PER_DAY,
                    prefix_ref=scored_prefix.forecast.prefix_ref,
                ),
                strict=True,
            )
        )
        for scored_prefix in scored_prefixes
    ]
