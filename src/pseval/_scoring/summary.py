import dataclasses
from collections.abc import Sequence

import pandas as pd


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """Equal-weight means of every metric.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: One value per metric, indexed by metric name.
    """

    prefixes: int
    overall: pd.Series


def summarize(frame: pd.DataFrame, names: Sequence[str]) -> Summary:
    """Equal-weight means of the metric columns `names`.

    Args:
        frame: One row per prefix, holding `names`.
        names: The metric columns to average.

    Returns:
        Summary: The means of every metric of `names`.
    """
    return Summary(
        prefixes=len(frame),
        overall=frame[list(names)].mean(),
    )
