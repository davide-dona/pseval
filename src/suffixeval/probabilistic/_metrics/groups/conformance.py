from collections.abc import Sequence

from suffixeval._metrics import conformance
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval.probabilistic import _forecast as forecast_lib

# The metrics of the conformance group, in column order.
NAMES = ('conformance/sample_rate',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    declare: declare_lib.DeclareModel,
) -> list[dict[str, float]]:
    """Return the fraction of each prefix's samples whose completed trace satisfies the Declare
    model.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        declare: The Declare model mined on train.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(zip(NAMES, (float(conforms.mean()),), strict=True))
        for conforms in conformance.completed_case_conformance(
            scored_prefixes=scored_prefixes, declare=declare
        )
    ]
