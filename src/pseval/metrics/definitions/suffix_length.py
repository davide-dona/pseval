import numpy as np

from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def suffix_length(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The suffix length columns of one inputs."""
    forecast = inputs.pairing.forecast
    lengths = forecast.lengths.astype(np.float64)  # [K]
    observed_length = float(len(inputs.pairing.observed))
    return {
        'suffix_length_crps': scoring_rules.crps(lengths, observed_length),
        'suffix_length_crps_spread': scoring_rules.crps_spread(lengths),
        'suffix_length_truth_quantile': scoring_rules.randomized_pit(
            lengths, observed_length, noise=inputs.pit_noise
        ),
        'truncated_sample_rate': float(forecast.truncated.mean()),
    }


FAMILY = metric_lib.MetricFamily(
    name='suffix_length',
    metrics=(
        metric_lib.Metric(name='suffix_length_crps', proper=True),
        metric_lib.Metric(name='suffix_length_crps_spread'),
        metric_lib.Metric(name='suffix_length_truth_quantile'),
        metric_lib.Metric(name='truncated_sample_rate'),
    ),
    compute=suffix_length,
)
