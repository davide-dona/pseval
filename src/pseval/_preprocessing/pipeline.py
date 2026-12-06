import pathlib

import numpy as np
import pandas as pd

from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._log import store as log_store
from pseval._preprocessing import filters
from pseval._preprocessing import split as split_lib


def read_original(source: recipe_lib.Source, path: pathlib.Path) -> pd.DataFrame:
    """Read an original log, renaming its structural columns to the canonical ones.

    Args:
        source: How to read the original log, naming its structural columns.
        path: The original log, a CSV file.

    Returns:
        The log as read, one row per event, the case columns repeated on every event of a case.
        The case id and text columns are text, the other columns as pandas infers them, and the
        timestamp parsed.

    Raises:
        ValueError: If a column other than the source's structural ones already holds a canonical
            name, which the renaming would duplicate, or a case column is not one of the other
            columns, takes the name of a column the log format adds, or varies within a case.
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
    attributes = log.columns.difference(list(renaming))
    canonical = {*renaming.values(), 'case_start', 'inter_event_minutes'}
    clashing = sorted(canonical.intersection(attributes))
    if clashing:
        raise ValueError(f'The original log already has the canonical columns {clashing}')
    # A case column must be an attribute column, so neither structural nor canonical.
    invalid = sorted(set(source.case_columns).difference(attributes))
    if invalid:
        raise ValueError(f'The case columns {invalid} are not attribute columns of the log')
    log_store.check_case_columns(source.case_columns)
    log = log.rename(columns=renaming)
    if source.case_columns:
        counts = log.groupby('case_id')[list(source.case_columns)].nunique(dropna=False)
        varying = counts.columns[(counts > 1).any()].tolist()
        if varying:
            raise ValueError(f'The case columns {varying} vary within a case')
    log['timestamp'] = pd.to_datetime(log['timestamp'], format='mixed')
    return log


def length_cutoff(protocol: recipe_lib.Protocol, log: pd.DataFrame) -> int:
    """The case length above which a case is dropped.

    Args:
        protocol: The protocol, setting the length percentile.
        log: The original log as read.

    Returns:
        int: The `max_length_percentile` of case lengths in events, rounded up.
    """
    return int(np.ceil(np.percentile(filters.case_lengths(log), protocol.max_length_percentile)))


def split_log(
    protocol: recipe_lib.Protocol,
    log: pd.DataFrame,
    *,
    max_length: int,
    case_columns: tuple[str, ...],
) -> splits_lib.Splits:
    """Filter, sort, and split an original log.

    Drops the cases running longer than the duration percentile or holding more than
    `max_length` events, both read off the log as read. The duration percentile is also the width
    of the end window, which ends at the last event of what the outlier filter left: the cases
    starting inside it are dropped, since they may not be seen finishing. Sorts the rest, adds each
    event's inter-event minutes, and splits it out of time.

    Args:
        protocol: The protocol, setting the filter percentiles and the split.
        log: The original log as read by `read_original`.
        max_length: The case length cutoff, from `length_cutoff` on the same log.
        case_columns: The case attribute columns, constant within every case.

    Returns:
        splits_lib.Splits: The split of the kept cases.
    """
    max_duration_days = float(
        np.percentile(filters.case_durations(log), protocol.max_duration_percentile)
    )
    log = filters.drop_outlier_cases(
        log, max_duration_days=max_duration_days, max_length=max_length
    )

    # Every kept case lasts at most the window, so the ones starting before it are seen finishing.
    window_start = log['timestamp'].max() - pd.Timedelta(days=max_duration_days)
    log = filters.drop_cases_starting_late(log, window_start=window_start)

    # Split the log out of time
    return split_lib.out_of_time_split(
        split_lib.add_inter_event_minutes(split_lib.sort_log(log)),
        validation_fraction=protocol.validation_fraction,
        test_fraction=protocol.test_fraction,
        window_start=window_start,
        case_columns=case_columns,
    )
