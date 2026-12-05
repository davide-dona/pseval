from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics import _scoring_rules as scoring_rules


class SignatureKernelScore(metrics_base.Metric):
    """The fair kernel score of the samples under the signature kernel of activities and times."""

    name = 'signature_kernel_score'
    family = metrics_base.Family.JOINT
    proper = True

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        gram = inputs.signature_gram  # [K + 1, K + 1], the observed suffix last
        return scoring_rules.kernel_score(gram[:-1, :-1], gram[:-1, -1])
