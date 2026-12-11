from collections.abc import Sequence

import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pair as pair_lib
from pseval.metrics import _scoring_rules as scoring_rules

MINUTES_PER_DAY = 1440.0


class RemainingTimeMetrics(metrics_base.FamilyMetrics):
    """Scores the sampled remaining times, in days: their fair CRPS, its spread term, and the
    randomized PIT of the observed remaining time among them."""

    metrics = (
        metrics_base.Metric(name='remaining_time_crps_days', proper=True),
        metrics_base.Metric(name='remaining_time_crps_spread_days', proper=False),
        metrics_base.Metric(name='remaining_time_truth_quantile', proper=False),
    )

    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        return [
            scoring_rules.scalar_scores(
                samples=np.array([sample.inter_event_minutes.sum() for sample in pair.forecast])
                / MINUTES_PER_DAY,
                observed=float(pair.observed.inter_event_minutes.sum()) / MINUTES_PER_DAY,
                prefix_ref=pair.forecast.prefix_ref,
            )
            for pair in pairs
        ]
