from collections.abc import Sequence

from suffixeval._metrics import conformance
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval.point import _prediction as prediction_lib

# The metrics of the conformance group, in column order.
NAMES = ('conformance/conforms',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[prediction_lib.Prediction]],
    *,
    declare: declare_lib.DeclareModel,
) -> list[dict[str, float]]:
    """Return 1 for each prefix whose predicted suffix completes it into a case satisfying the
    Declare model, and 0 for any other.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        declare: The Declare model mined on train.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(zip(NAMES, (float(conforms[0]),), strict=True))
        for conforms in conformance.completed_case_conformance(
            scored_prefixes=scored_prefixes, declare=declare
        )
    ]
