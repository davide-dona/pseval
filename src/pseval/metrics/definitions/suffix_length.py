import numpy as np

from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def suffix_length(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The suffix length columns of one inputs."""
    suffix_lengths = inputs.pairing.lengths.astype(np.float64)  # [K + 1], observed last
    lengths, observed_length = suffix_lengths[:-1], float(suffix_lengths[-1])
    return {
        'suffix_length_crps': scoring_rules.crps(lengths, observed_length),
        'suffix_length_crps_spread': scoring_rules.crps_spread(lengths),
        'suffix_length_truth_quantile': scoring_rules.randomized_pit(
            lengths, observed_length, noise=inputs.pit_noise
        ),
        'truncated_sample_rate': float(inputs.pairing.truncated.mean()),
    }


FAMILY = metric_lib.MetricFamily(
    name='suffix_length',
    metrics=(
        metric_lib.Metric(name=metric_lib.MetricName('suffix_length_crps'), proper=True),
        metric_lib.Metric(name=metric_lib.MetricName('suffix_length_crps_spread')),
        metric_lib.Metric(name=metric_lib.MetricName('suffix_length_truth_quantile')),
        metric_lib.Metric(name=metric_lib.MetricName('truncated_sample_rate')),
    ),
    compute=suffix_length,
)
