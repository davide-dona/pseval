from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib
from pseval.metrics.functions import scoring_rules


def support(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The support columns of one inputs."""
    witnesses = inputs.soft_witnesses
    return {
        'declare_support_brier': float(
            scoring_rules.fair_brier(witnesses[:-1], witnesses[-1]).mean()
        )
    }


FAMILY = metric_lib.MetricFamily(
    name='support',
    metrics=(metric_lib.Metric(name=metric_lib.MetricName('declare_support_brier'), proper=True),),
    compute=support,
)
