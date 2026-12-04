import numpy as np

from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def suffix_length(inputs: inputs_lib.MetricInputs) -> tuple[float, ...]:
    """The suffix length columns of one inputs, in `FAMILY` order."""
    suffix_lengths = inputs.pairing.lengths.astype(np.float64)  # [K + 1], observed last
    lengths, observed_length = suffix_lengths[:-1], float(suffix_lengths[-1])
    return (
        scoring_rules.crps(lengths, observed_length),
        scoring_rules.crps_spread(lengths),
        scoring_rules.randomized_pit(lengths, observed_length, noise=inputs.pit_noise),
        float(inputs.pairing.truncated.mean()),
    )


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
