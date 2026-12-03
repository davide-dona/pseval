from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib


def conformance(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The conformance columns of one inputs."""
    return {
        'full_conformance_sample_rate': float(inputs.sample_full_conformance.mean()),
        'full_conformance_observed': inputs.observed_full_conformance,
    }


FAMILY = metric_lib.MetricFamily(
    name='conformance',
    metrics=(
        metric_lib.Metric(name=metric_lib.MetricName('full_conformance_sample_rate')),
        metric_lib.Metric(name=metric_lib.MetricName('full_conformance_observed')),
    ),
    compute=conformance,
)
