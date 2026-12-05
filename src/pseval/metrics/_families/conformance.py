from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib


class FullConformanceSampleRate(metrics_base.Metric):
    """The fraction of samples whose completed trace satisfies the Declare model."""

    name = 'full_conformance_sample_rate'
    family = metrics_base.Family.CONFORMANCE

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        return float(inputs.sample_full_conformance.mean())


class FullConformanceObserved(metrics_base.Metric):
    """Whether the trace completed by the observed suffix satisfies the Declare model."""

    name = 'full_conformance_observed'
    family = metrics_base.Family.CONFORMANCE

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        return inputs.observed_full_conformance
