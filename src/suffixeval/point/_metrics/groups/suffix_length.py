from collections.abc import Sequence

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval.point import _prediction as prediction_lib

# The metrics of the suffix length group, in column order.
NAMES = ('suffix_length/absolute_error',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[prediction_lib.Prediction]],
) -> list[dict[str, float]]:
    """Return the absolute error of each predicted suffix length, in events.

    Args:
        scored_prefixes: The scored prefixes, at least one.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(
            zip(
                NAMES,
                (float(abs(len(scored_prefix.answer.suffix) - len(scored_prefix.observed))),),
                strict=True,
            )
        )
        for scored_prefix in scored_prefixes
    ]
