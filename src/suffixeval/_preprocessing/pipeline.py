import pathlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from suffixeval._log import case as case_lib
from suffixeval._preprocessing import filters
from suffixeval._preprocessing import split as split_lib
from suffixeval._task import recipe as recipe_lib
from suffixeval._task import splits as splits_lib


def read_original(source: recipe_lib.Source, path: pathlib.Path) -> list[case_lib.Case]:
    """Read an original log into its cases, checking it holds what a task needs.

    Args:
        source: How to read the original log, naming its structural columns.
        path: The original log, a CSV file.

    Returns:
        The cases of the log, each with its events in time order, without the events missing a
        case id, which belong to no case. The case id, activity, resource, and text columns are
        text, the other columns as pandas infers them, and the timestamps parsed into naive UTC.
        Only an empty field is a missing value.

    Raises:
        ValueError: If the log lacks a structural column, misses an activity or a timestamp, or a
            case column is a structural column, is not a column of the log, or varies within a
            case.
    """
    structural = [
        source.case_column,
        source.activity_column,
        source.resource_column,
        source.timestamp_column,
    ]
    log = pd.read_csv(
        path,
        sep=source.separator,
        dtype=dict.fromkeys(
            [
                source.case_column,
                source.activity_column,
                source.resource_column,
                *source.text_columns,
            ],
            str,
        ),
        # Only an empty field is missing: text such as NA can be a real case id or label.
        keep_default_na=False,
        na_values=[''],
    )
    absent = sorted(set(structural).difference(log.columns))
    if absent:
        raise ValueError(f'The original log lacks the structural columns {absent}')
    # An event without a case id belongs to no case, so it is dropped. A missing resource is
    # allowed: many logs do not record one for every event.
    log = log[log[source.case_column].notna()]
    incomplete = [
        name for name in (source.activity_column, source.timestamp_column) if log[name].isna().any()
    ]
    if incomplete:
        raise ValueError(f'The columns {incomplete} miss values')
    # A case column must be a column of the log other than a structural one.
    invalid = sorted(set(source.case_columns).difference(log.columns.difference(structural)))
    if invalid:
        raise ValueError(f'The case columns {invalid} are not attribute columns of the log')
    if source.case_columns:
        counts = log.groupby(source.case_column)[list(source.case_columns)].nunique(dropna=False)
        varying = counts.columns[(counts > 1).any()].tolist()
        if varying:
            raise ValueError(f'The case columns {varying} vary within a case')
    # Parsing into UTC accepts a log mixing UTC offsets, as one in local time across a daylight
    # saving change does, and leaves a timestamp without an offset as it is.
    timestamps = pd.to_datetime(log[source.timestamp_column], format='mixed', utc=True)
    log[source.timestamp_column] = timestamps.dt.tz_localize(None)
    return _cases_of(log, source=source)


def length_cutoff(protocol: recipe_lib.Protocol, cases: Sequence[case_lib.Case]) -> int:
    """The case length above which a case is dropped.

    Args:
        protocol: The protocol, setting the length percentile.
        cases: The cases of the original log as read.

    Returns:
        int: The `max_length_percentile` of case lengths in events, rounded up.
    """
    lengths = [len(case) for case in cases]
    return int(np.ceil(np.percentile(lengths, protocol.max_length_percentile)))


def split_log(
    protocol: recipe_lib.Protocol,
    cases: Sequence[case_lib.Case],
    *,
    max_length: int,
) -> splits_lib.Splits:
    """Filter, sort, and split the cases of an original log.

    Drops the cases running longer than the duration percentile or holding more than
    `max_length` events, both read off the log as read. The duration percentile is also the width
    of the end window, which ends at the last event of what the outlier filter left: the cases
    starting inside it are dropped, since they may not be seen finishing. Sorts the rest and
    splits them out of time.

    Args:
        protocol: The protocol, setting the filter percentiles and the split.
        cases: The cases of the original log as read by `read_original`.
        max_length: The case length cutoff, from `length_cutoff` on the same cases.

    Returns:
        splits_lib.Splits: The split of the kept cases.
    """
    max_duration_days = float(
        np.percentile(
            [filters.duration_days(case) for case in cases], protocol.max_duration_percentile
        )
    )
    cases = filters.drop_outlier_cases(
        cases, max_duration_days=max_duration_days, max_length=max_length
    )

    # Every kept case lasts at most the window, so the ones starting before it are seen finishing.
    last_event = max(case.stop for case in cases)
    window_start = last_event - pd.Timedelta(days=max_duration_days).to_timedelta64()
    cases = filters.drop_cases_starting_late(cases, window_start=window_start)

    # Split the log out of time
    return split_lib.out_of_time_split(
        split_lib.sort_cases(cases),
        validation_fraction=protocol.validation_fraction,
        test_fraction=protocol.test_fraction,
        window_start=window_start,
    )


def _cases_of(log: pd.DataFrame, source: recipe_lib.Source) -> list[case_lib.Case]:
    """Gather the rows of an original log into its cases.

    Each case's events are put in time order by a stable sort, so events sharing a timestamp keep
    the order the log gave them, which is the order prefix lengths count events in.

    Args:
        log: The log as read, one row per event, its timestamps parsed into naive UTC.
        source: How the log was read, naming its structural and case columns.

    Returns:
        list[case_lib.Case]: The cases, in order of first appearance in the log.
    """
    # Nanosecond resolution, as a log file stores, whatever resolution pandas parsed.
    times = log[source.timestamp_column].to_numpy().astype('datetime64[ns]')
    activities = log[source.activity_column].to_numpy()
    resources = log[source.resource_column].to_numpy()
    # Every column other than the structural and case ones is an event attribute.
    structural = {
        source.case_column,
        source.activity_column,
        source.resource_column,
        source.timestamp_column,
        *source.case_columns,
    }
    event_attributes = {
        name: log[name].to_numpy() for name in log.columns if name not in structural
    }
    # The rows of each case, in time order.
    rows = [
        positions[np.argsort(times[positions], kind='stable')]
        for positions in log.groupby(source.case_column, sort=False).indices.values()
    ]
    firsts = [case_rows[0] for case_rows in rows]
    case_ids = log[source.case_column].to_numpy()[firsts]
    attributes = log.iloc[firsts][list(source.case_columns)].to_dict('records')
    return [
        case_lib.Case(
            case_id=case_lib.CaseId(case_id),
            timestamps=times[case_rows],
            activities=activities[case_rows],
            resources=resources[case_rows],
            attributes=case_attributes,
            event_attributes={name: column[case_rows] for name, column in event_attributes.items()},
        )
        for case_id, case_attributes, case_rows in zip(case_ids, attributes, rows, strict=True)
    ]
