from collections.abc import Sequence

import numpy as np

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.scoring_rules import scalar as scalar_rules

# The metrics of the suffix length group, in column order.
NAMES = ('suffix_length/crps', 'suffix_length/crps_spread', 'suffix_length/pit')


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
) -> list[dict[str, float]]:
    """Return the fair CRPS of each prefix's sampled suffix lengths, its spread term, and the
    randomized PIT of the observed length among them.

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
                    samples=scored_prefix.answer.lengths.astype(np.float64),
                    observed=float(len(scored_prefix.observed)),
                    prefix_ref=scored_prefix.answer.prefix_ref,
                ),
                strict=True,
            )
        )
        for scored_prefix in scored_prefixes
    ]
