from pseval.metrics.functions.scoring_rules import fair_brier
from pseval.metrics.inputs import MetricInputs


def support(inputs: MetricInputs) -> dict[str, float]:
    """The support columns of one inputs."""
    witnesses = inputs.soft_witnesses
    return {'declare_support_brier': float(fair_brier(witnesses[:-1], witnesses[-1]).mean())}
