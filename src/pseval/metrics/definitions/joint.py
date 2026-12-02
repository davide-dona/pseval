from pseval.metrics import inputs as inputs_lib
from pseval.metrics.functions import scoring_rules


def joint(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The joint activity and time columns of one inputs."""
    gram = inputs.signature_gram  # [K + 1, K + 1], the observed suffix last
    return {'signature_kernel_score': scoring_rules.kernel_score(gram[:-1, :-1], gram[:-1, -1])}
