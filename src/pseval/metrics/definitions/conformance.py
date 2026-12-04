from pseval.metrics import inputs as inputs_lib
from pseval.metrics import metric as metric_lib


def conformance(inputs: inputs_lib.MetricInputs) -> tuple[float, ...]:
    """The conformance columns of one inputs, in `FAMILY` order."""
    return (float(inputs.sample_full_conformance.mean()), inputs.observed_full_conformance)


FAMILY = metric_lib.MetricFamily(
    name='conformance',
    metrics=(
        metric_lib.Metric(name='full_conformance_sample_rate'),
        metric_lib.Metric(name='full_conformance_observed'),
    ),
    compute=conformance,
)
