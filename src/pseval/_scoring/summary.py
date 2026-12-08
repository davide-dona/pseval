import dataclasses

import pandas as pd

from pseval.metrics import _evaluator as evaluator_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """Equal-weight means of every metric.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: One value per metric, indexed by metric name.
    """

    prefixes: int
    overall: pd.Series


def summarize(frame: pd.DataFrame) -> Summary:
    """Equal-weight means of every metric column.

    Args:
        frame: One scores file row per prefix.

    Returns:
        Summary: The mean of every metric.
    """
    return Summary(prefixes=len(frame), overall=frame[evaluator_lib.metric_names()].mean())
