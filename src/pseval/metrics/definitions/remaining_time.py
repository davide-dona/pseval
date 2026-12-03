from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules

MINUTES_PER_DAY = 1440.0


def remaining_time(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The remaining-time columns of one inputs."""
    suffix_days = inputs.pairing.remaining_time_minutes / MINUTES_PER_DAY  # [K + 1], observed last
    days, observed_days = suffix_days[:-1], float(suffix_days[-1])
    return {
        'remaining_time_crps_days': scoring_rules.crps(days, observed_days),
        'remaining_time_crps_spread_days': scoring_rules.crps_spread(days),
        'remaining_time_truth_quantile': scoring_rules.randomized_pit(
            days, observed_days, noise=inputs.pit_noise
        ),
    }


FAMILY = metric_lib.MetricFamily(
    name='remaining_time',
    metrics=(
        metric_lib.Metric(name=metric_lib.MetricName('remaining_time_crps_days'), proper=True),
        metric_lib.Metric(name=metric_lib.MetricName('remaining_time_crps_spread_days')),
        metric_lib.Metric(name=metric_lib.MetricName('remaining_time_truth_quantile')),
    ),
    compute=remaining_time,
)
