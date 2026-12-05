from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics import _scoring_rules as scoring_rules


class ActivityKernelScore(metrics_base.Metric):
    """The fair kernel score of the samples under the signature kernel of activities alone."""

    name = 'activity_kernel_score'
    family = metrics_base.Family.ACTIVITY
    proper = True

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        gram = inputs.activity_gram  # [K + 1, K + 1], the observed suffix last
        return scoring_rules.kernel_score(gram[:-1, :-1], gram[:-1, -1])


class ActivityKernelSpread(metrics_base.Metric):
    """The spread term of the activity kernel score."""

    name = 'activity_kernel_spread'
    family = metrics_base.Family.ACTIVITY

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        return scoring_rules.kernel_spread(inputs.activity_gram[:-1, :-1])
