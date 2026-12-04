from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def activity(inputs: inputs_lib.MetricInputs) -> tuple[float, ...]:
    """The activity columns of one inputs, in `FAMILY` order."""
    gram = inputs.activity_gram  # [K + 1, K + 1], the observed suffix last
    return (
        scoring_rules.kernel_score(gram[:-1, :-1], gram[:-1, -1]),
        scoring_rules.kernel_spread(gram[:-1, :-1]),
    )


FAMILY = metric_lib.MetricFamily(
    name='activity',
    metrics=(
        metric_lib.Metric(name='activity_kernel_score', proper=True),
        metric_lib.Metric(name='activity_kernel_spread'),
    ),
    compute=activity,
)
