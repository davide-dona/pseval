import dataclasses
import pathlib

import numpy as np
import pandas as pd

from pseval import data
from pseval.preprocessing import filters, specs
from pseval.preprocessing import split as split_lib


@dataclasses.dataclass(frozen=True)
class PreparedLog:
    """An original log filtered, sorted, and split, with the length cap of its draws.

    Attributes:
        split: The out-of-time split of the kept cases.
        max_suffix_length: The case length cutoff in events, also the most events a draw may hold.
    """

    split: split_lib.OutOfTimeSplit
    max_suffix_length: int


def read_original(spec: specs.DatasetSpec, path: pathlib.Path) -> pd.DataFrame:
    """Read an original log, renaming its structural columns to the canonical ones.

    Returns:
        The log as read, one row per event. The case and text columns are text, the other
        columns as pandas infers them, and the timestamp parsed.
    """
    log = pd.read_csv(
        path,
        sep=spec.separator,
        dtype=dict.fromkeys([spec.case_column, *spec.text_columns], str),
    )
    log = log.rename(
        columns={
            spec.case_column: data.CASE_KEY,
            spec.activity_column: data.ACTIVITY_KEY,
            spec.resource_column: data.RESOURCE_KEY,
            spec.timestamp_column: data.TIMESTAMP_KEY,
        }
    )
    log[data.TIMESTAMP_KEY] = pd.to_datetime(log[data.TIMESTAMP_KEY], format='mixed')
    return log


def split_log(spec: specs.DatasetSpec, original: pathlib.Path) -> PreparedLog:
    """Filter, sort, and split an original log.

    Drops the cases running longer than the duration percentile or longer than the length
    percentile, both read off the log as read, then the cases starting too late to be seen
    finishing, read off what the outlier filter left. Sorts the rest, adds each event's
    inter-event minutes, and splits it out of time.

    Returns:
        The split, and the length cutoff as the length cap of every draw.
    """
    log = read_original(spec, original)
    # Get the duration and length cutoffs
    max_duration_days = float(
        np.percentile(filters.case_durations(log), spec.max_duration_percentile)
    )
    max_length = int(np.ceil(np.percentile(filters.case_lengths(log), spec.max_length_percentile)))
    # Drop the cases that are too long or too short
    log = filters.drop_outlier_cases(
        log, max_duration_days=max_duration_days, max_length=max_length
    )

    # Drop the cases starting too late to be seen finishing, so the test cases are not truncated
    min_observed_days = float(
        np.percentile(filters.case_durations(log), spec.min_observed_duration_percentile)
    )
    log = filters.drop_cases_starting_late(log, min_observed_days=min_observed_days)

    # Split the log out of time
    split = split_lib.out_of_time_split(
        split_lib.add_inter_event_minutes(split_lib.sort_log(log)),
        validation_fraction=spec.validation_fraction,
        test_fraction=spec.test_fraction,
        seed=spec.split_seed,
    )
    return PreparedLog(split=split, max_suffix_length=max_length)
