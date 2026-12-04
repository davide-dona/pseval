import pathlib

import numpy as np
import pandas as pd

from pseval import log as log_lib
from pseval.benchmark import recipe as recipe_lib
from pseval.preprocessing import filters
from pseval.preprocessing import split as split_lib


def read_original(source: recipe_lib.Source, path: pathlib.Path) -> pd.DataFrame:
    """Read an original log, renaming its structural columns to the canonical ones.

    Args:
        source: How to read the original log, naming its structural columns.
        path: The original log, a CSV file.

    Returns:
        The log as read, one row per event. The case and text columns are text, the other
        columns as pandas infers them, and the timestamp parsed.

    Raises:
        ValueError: If a column other than the source's structural ones already holds a canonical
            name, which the renaming would duplicate.
    """
    log = pd.read_csv(
        path,
        sep=source.separator,
        dtype=dict.fromkeys([source.case_column, *source.text_columns], str),
    )
    renaming = {
        source.case_column: 'case_id',
        source.activity_column: 'activity',
        source.resource_column: 'resource',
        source.timestamp_column: 'timestamp',
    }
    canonical = {*renaming.values(), 'inter_event_minutes', log_lib.SHORTEST_PREFIX_LENGTH}
    clashing = sorted(canonical.intersection(log.columns.difference(list(renaming))))
    if clashing:
        raise ValueError(f'The original log already has the canonical columns {clashing}')
    log = log.rename(columns=renaming)
    log['timestamp'] = pd.to_datetime(log['timestamp'], format='mixed')
    return log


def length_cutoff(protocol: recipe_lib.Protocol, log: pd.DataFrame) -> int:
    """The case length above which a case is dropped, also the most events a sample may hold.

    Args:
        protocol: The protocol, setting the length percentile.
        log: The original log as read.

    Returns:
        int: The `max_length_percentile` of case lengths in events, rounded up.
    """
    return int(np.ceil(np.percentile(filters.case_lengths(log), protocol.max_length_percentile)))


def split_log(
    protocol: recipe_lib.Protocol, log: pd.DataFrame, *, max_length: int
) -> split_lib.OutOfTimeSplit:
    """Filter, sort, and split an original log.

    Drops the cases running longer than the duration percentile or holding more than
    `max_length` events, both read off the log as read, then the cases starting too late to be
    seen finishing, read off what the outlier filter left. Sorts the rest, adds each event's
    inter-event minutes, and splits it out of time.

    Args:
        protocol: The protocol, setting the filter percentiles and the split.
        log: The original log as read by `read_original`.
        max_length: The case length cutoff, from `length_cutoff` on the same log.

    Returns:
        split_lib.OutOfTimeSplit: The split of the kept cases.
    """
    max_duration_days = float(
        np.percentile(filters.case_durations(log), protocol.max_duration_percentile)
    )
    log = filters.drop_outlier_cases(
        log, max_duration_days=max_duration_days, max_length=max_length
    )

    # Drop the cases starting too late to be seen finishing, so the test cases are not truncated
    min_observed_days = float(
        np.percentile(filters.case_durations(log), protocol.min_observed_duration_percentile)
    )
    log = filters.drop_cases_starting_late(log, min_observed_days=min_observed_days)

    # Split the log out of time
    return split_lib.out_of_time_split(
        split_lib.add_inter_event_minutes(split_lib.sort_log(log)),
        validation_fraction=protocol.validation_fraction,
        test_fraction=protocol.test_fraction,
        seed=protocol.split_seed,
    )
