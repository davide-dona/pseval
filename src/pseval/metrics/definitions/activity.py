from pseval.metrics.functions.scoring_rules import kernel_score, kernel_spread
from pseval.metrics.inputs import MetricInputs


def activity(inputs: MetricInputs) -> dict[str, float]:
    """The activity columns of one inputs."""
    gram = inputs.activity_gram  # [K + 1, K + 1], the observed suffix last
    return {
        'activity_kernel_score': kernel_score(gram[:-1, :-1], gram[:-1, -1]),
        'activity_kernel_spread': kernel_spread(gram[:-1, :-1]),
    }
