import dataclasses

import pandas as pd

from pseval.metrics import _evaluator as evaluator_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """Equal-weight means of every metric.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: The mean of each metric, by metric name, in `pseval.metrics.metric_names()`
            order.
    """

    prefixes: int
    overall: dict[str, float]


def summarize(frame: pd.DataFrame) -> Summary:
    """Equal-weight means of every metric column.

    Args:
        frame: One scores file row per prefix.

    Returns:
        Summary: The mean of every metric.
    """
    return Summary(
        prefixes=len(frame),
        overall={name: float(frame[name].mean()) for name in evaluator_lib.metric_names()},
    )
