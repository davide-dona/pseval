from collections.abc import Sequence

import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _scoring_rules as scoring_rules
from pseval.metrics._families import scalar_view

MINUTES_PER_DAY = 1440.0


class RemainingTimeMetrics(metrics_base.FamilyMetrics[scalar_view.ScalarView]):
    """Scores the sampled remaining times, in days: their fair CRPS, its spread term, and the
    randomized PIT of the observed remaining time among them."""

    family = metrics_base.Family.REMAINING_TIME
    metrics = (
        metrics_base.Metric(name='remaining_time_crps_days', proper=True, compute=scalar_view.crps),
        metrics_base.Metric(
            name='remaining_time_crps_spread_days', proper=False, compute=scalar_view.crps_spread
        ),
        metrics_base.Metric(
            name='remaining_time_truth_quantile',
            proper=False,
            compute=scalar_view.truth_quantile,
        ),
    )

    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[scalar_view.ScalarView]:
        return [
            scalar_view.ScalarView(
                samples=np.array([sample.inter_event_minutes.sum() for sample in pairing.forecast])
                / MINUTES_PER_DAY,
                observed=float(pairing.observed.inter_event_minutes.sum()) / MINUTES_PER_DAY,
                pit_noise=scoring_rules.pit_noise(pairing.prefix_ref),
            )
            for pairing in pairings
        ]
