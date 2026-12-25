from collections.abc import Sequence

from suffixeval._metrics import remaining_time
from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval.point import _prediction as prediction_lib

# The metrics of the remaining time group, in column order.
NAMES = ('remaining_time/absolute_error_days',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[prediction_lib.Prediction]],
) -> list[dict[str, float]]:
    """Return the absolute error of each predicted remaining time, in days.

    Args:
        scored_prefixes: The scored prefixes, at least one.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(
            zip(
                NAMES,
                (
                    abs(
                        remaining_time.remaining_days(scored_prefix.answer.suffix)
                        - remaining_time.remaining_days(scored_prefix.observed)
                    ),
                ),
                strict=True,
            )
        )
        for scored_prefix in scored_prefixes
    ]
