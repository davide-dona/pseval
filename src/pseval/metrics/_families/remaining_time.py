import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics import _scoring_rules as scoring_rules

MINUTES_PER_DAY = 1440.0


def _days(inputs: inputs_lib.MetricInputs) -> tuple[np.ndarray, float]:
    """`[K]` remaining days of each sample, and the remaining days of the observed suffix."""
    pairing = inputs.pairing
    sample_minutes = np.array([suffix.inter_event_minutes.sum() for suffix in pairing.forecast])
    observed_minutes = float(pairing.observed.inter_event_minutes.sum())
    return sample_minutes / MINUTES_PER_DAY, observed_minutes / MINUTES_PER_DAY


class RemainingTimeCrpsDays(metrics_base.Metric):
    """The fair CRPS of the sampled remaining times, in days."""

    name = 'remaining_time_crps_days'
    family = metrics_base.Family.REMAINING_TIME
    proper = True

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        days, observed_days = _days(inputs)
        return scoring_rules.crps(days, observed_days)


class RemainingTimeCrpsSpreadDays(metrics_base.Metric):
    """The spread term of the remaining time CRPS, in days."""

    name = 'remaining_time_crps_spread_days'
    family = metrics_base.Family.REMAINING_TIME

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        days, _ = _days(inputs)
        return scoring_rules.crps_spread(days)


class RemainingTimeTruthQuantile(metrics_base.Metric):
    """The randomized PIT of the observed remaining time among the sampled remaining times."""

    name = 'remaining_time_truth_quantile'
    family = metrics_base.Family.REMAINING_TIME

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        days, observed_days = _days(inputs)
        return scoring_rules.randomized_pit(days, observed_days, noise=inputs.pit_noise)
