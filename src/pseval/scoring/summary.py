import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from pseval.metrics import metric as metric_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Summary:
    """One value per metric, overall and by length: equal-weight means, or their skill.

    Attributes:
        prefixes: How many prefixes were summarized.
        overall: One value per metric, indexed by metric name.
        by_prefix_length: One row per prefix length present, ascending, with a `prefixes` column
            counting its prefixes.
        by_suffix_length: One row per true suffix length present, ascending, with a `prefixes`
            column counting its prefixes.
    """

    prefixes: int
    overall: pd.Series
    by_prefix_length: pd.DataFrame
    by_suffix_length: pd.DataFrame


def means(values: pd.DataFrame) -> pd.Series:
    """Column means, each sum exactly rounded, so the row order does not change them."""
    return pd.Series({column: math.fsum(values[column]) / len(values) for column in values})


def _bucket_means(
    frame: pd.DataFrame, column: str, names: Sequence[metric_lib.MetricName]
) -> pd.DataFrame:
    rows = {
        length: pd.concat([pd.Series({'prefixes': len(group)}), means(group[list(names)])])
        for length, group in frame.groupby(column, sort=True)
    }
    buckets = pd.DataFrame.from_dict(rows, orient='index')
    buckets.index.name = column
    return buckets.astype({'prefixes': np.int64})


def summarize(frame: pd.DataFrame, names: Sequence[metric_lib.MetricName]) -> Summary:
    """Equal-weight means of the metric columns `names`, overall, by prefix length, and by true
    suffix length.

    Args:
        frame: One row per prefix, holding `prefix_length`, `suffix_length`, and `names`.
        names: The metric columns to average.

    Returns:
        Summary: The means of every metric of `names`.
    """
    return Summary(
        prefixes=len(frame),
        overall=means(frame[list(names)]),
        by_prefix_length=_bucket_means(frame=frame, column='prefix_length', names=names),
        by_suffix_length=_bucket_means(frame=frame, column='suffix_length', names=names),
    )
