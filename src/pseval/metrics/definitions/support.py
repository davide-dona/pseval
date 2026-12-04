from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def support(inputs: inputs_lib.MetricInputs) -> tuple[float, ...]:
    """The support columns of one inputs, in `FAMILY` order."""
    witnesses = inputs.soft_witnesses
    return (float(scoring_rules.fair_brier(witnesses[:-1], witnesses[-1]).mean()),)


FAMILY = metric_lib.MetricFamily(
    name='support',
    metrics=(metric_lib.Metric(name='declare_support_brier', proper=True),),
    compute=support,
)
