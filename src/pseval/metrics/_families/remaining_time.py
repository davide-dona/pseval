from collections.abc import Sequence

import numpy as np
import torch

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _scoring_rules as scoring_rules

MINUTES_PER_DAY = 1440.0


class RemainingTimeMetrics(metrics_base.FamilyMetrics):
    """Scores the sampled remaining times, in days: their fair CRPS, its spread term, and the
    randomized PIT of the observed remaining time among them."""

    family = metrics_base.Family.REMAINING_TIME
    metrics = (
        metrics_base.Metric(name='remaining_time_crps_days', proper=True),
        metrics_base.Metric(name='remaining_time_crps_spread_days'),
        metrics_base.Metric(name='remaining_time_truth_quantile'),
    )

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        del device  # Nothing here is solved on a device.
        crps, spread, quantile = [], [], []
        for pairing in pairings:
            days = (
                np.array([sample.inter_event_minutes.sum() for sample in pairing.forecast])
                / MINUTES_PER_DAY
            )
            observed = float(pairing.observed.inter_event_minutes.sum()) / MINUTES_PER_DAY
            crps.append(scoring_rules.crps(days, observed))
            spread.append(scoring_rules.crps_spread(days))
            quantile.append(
                scoring_rules.randomized_pit(
                    days, observed, noise=scoring_rules.pit_noise(pairing.prefix_ref)
                )
            )
        return {
            'remaining_time_crps_days': np.array(crps),
            'remaining_time_crps_spread_days': np.array(spread),
            'remaining_time_truth_quantile': np.array(quantile),
        }
