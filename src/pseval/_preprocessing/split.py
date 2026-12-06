import numpy as np
import pandas as pd

from pseval._benchmark import splits as splits_lib
from pseval._log import log as log_lib


def sort_log(log: pd.DataFrame) -> pd.DataFrame:
    """Order a log by case start time, and the events of a case by their own timestamp.

    Returns:
        A reindexed copy. The sort is stable, so events sharing a timestamp keep the order the
        log gave them, which is the order prefix lengths count events in.
    """
    case_start = log.groupby('case_id')['timestamp'].min()
    rank = pd.Series(
        data=range(len(case_start)), index=case_start.sort_values(kind='mergesort').index
    )
    log = log.assign(_case_rank=log['case_id'].map(rank))
    log = log.sort_values(by=['_case_rank', 'timestamp'], kind='mergesort')
    return log.drop(columns='_case_rank').reset_index(drop=True)


def add_inter_event_minutes(log: pd.DataFrame) -> pd.DataFrame:
    """Add the minutes since the previous event of the same case, zero at a case's first event.

    Args:
        log: The log, each case's rows consecutive and in time order.

    Returns:
        A copy with the `inter_event_minutes` column in float64.
    """
    delta = log.groupby('case_id', sort=False)['timestamp'].diff()
    minutes = (delta.dt.total_seconds() / 60.0).fillna(0.0).astype(np.float64)
    return log.assign(inter_event_minutes=minutes)


def out_of_time_split(
    log: pd.DataFrame,
    *,
    validation_fraction: float,
    test_fraction: float,
    window_start: pd.Timestamp,
    case_columns: tuple[str, ...],
) -> splits_lib.Splits:
    """Split a log out of time into train and test, and slice validation off the end of train.

    Cases are ranked by start time, ties broken by case id. The separation is the start of the
    case at the `1 - test_fraction` quantile of that ranking. Train keeps the cases finished
    before it, test the cases still running at it, and validation the latest-starting
    `validation_fraction` of the train cases.

    Args:
        log: The filtered log, sorted by case start and then by timestamp, every case starting at
            or before `window_start`.
        validation_fraction: Fraction of the train cases moved to validation.
        test_fraction: Fraction of the cases the separation time is placed at.
        window_start: The start of the end window, which no scored test prefix ends after.
        case_columns: The case attribute columns, constant within every case, which move from
            the events to the cases.

    Returns:
        The three splits, each with its scored prefix lengths. Every train and validation prefix
        is scored. A test prefix is scored when it ends at or before `window_start` and, on a case
        started before the separation, after the separation.
    """
    # Get the start and stop timestamps of every case, indexed by case id in sorted order.
    edges = log.groupby('case_id')['timestamp'].agg(['min', 'max'])
    stops_ts = edges['max']
    # Rank the cases by start, the stable sort breaking ties by case id.
    ranked = edges['min'].sort_values(kind='mergesort').index

    # The first test case is the one ranked at the `1 - test_fraction` quantile of starts.
    first_test_case = int(len(ranked) * (1 - test_fraction))
    separation_ts = edges['min'].loc[ranked[first_test_case]]

    # The train cases are those finishing before the first test case's start, in start order.
    train_cases = ranked[(stops_ts.loc[ranked] < separation_ts).to_numpy()]
    # The validation cases are the latest-starting train cases.
    validation_cases = train_cases[len(train_cases) - int(len(train_cases) * validation_fraction) :]
    in_validation = log['case_id'].isin(validation_cases)
    in_train = log['case_id'].isin(train_cases) & ~in_validation

    # The test cases are those still running at the separation, including the crossing ones
    # ranked before the first test case.
    test_cases = stops_ts.index[(stops_ts >= separation_ts).to_numpy()]
    # Avoid evaluating the prefixes of a trace that started before the separation,
    # since they would be predicted with training data from their future.
    crossing = test_cases.difference(ranked[first_test_case:])
    test = log[log['case_id'].isin(test_cases)]
    return splits_lib.Splits(
        train=_log(log[in_train], case_columns=case_columns),
        validation=_log(log[in_validation], case_columns=case_columns),
        test=_log(
            test,
            case_columns=case_columns,
            shortest_prefix_lengths=_shortest_prefix_lengths(
                split=test, separation_ts=separation_ts, crossing=crossing
            ),
            longest_prefix_lengths=_longest_prefix_lengths(split=test, window_start=window_start),
        ),
    )


def _log(
    events: pd.DataFrame,
    *,
    case_columns: tuple[str, ...],
    shortest_prefix_lengths: pd.Series | None = None,
    longest_prefix_lengths: pd.Series | None = None,
) -> log_lib.Log:
    """Turn the rows of some whole cases, each case's rows consecutive and in time order, into a
    `Log` holding the case columns and the case start once per case, and no event timestamp.

    The scored prefix lengths are indexed by case. Without them, every prefix of a case is
    scored: from 1 to its length minus 1.
    """
    # A case starts at the first row and wherever the case differs from the row before.
    starts = np.flatnonzero(events['case_id'].ne(events['case_id'].shift()).to_numpy())
    # The first event of each case holds its start, and the inter-event minutes the rest.
    cases = events.iloc[starts][['case_id', 'timestamp', *case_columns]].rename(
        columns={'timestamp': 'case_start'}
    )
    case_offsets = np.append(starts, len(events))
    shortest = np.ones(len(cases), dtype=np.int64)
    if shortest_prefix_lengths is not None:
        shortest = shortest_prefix_lengths.loc[cases['case_id']].to_numpy(np.int64)
    longest = np.diff(case_offsets) - 1
    if longest_prefix_lengths is not None:
        longest = longest_prefix_lengths.loc[cases['case_id']].to_numpy(np.int64)
    return log_lib.Log(
        cases=cases,
        events=events.drop(columns=['case_id', 'timestamp', *case_columns]),
        case_offsets=case_offsets,
        shortest_prefix_lengths=shortest,
        longest_prefix_lengths=longest,
    )


def _shortest_prefix_lengths(
    split: pd.DataFrame, *, separation_ts: pd.Timestamp, crossing: pd.Index
) -> pd.Series:
    """Each case's shortest scored prefix length, indexed by case: on the crossing cases the
    first prefix reaching past the separation, and 1 on every other case.

    A crossing case ending exactly at the separation has no event past it, so it gets its own
    length, which leaves it no scored prefix."""
    rows = split[split['case_id'].isin(crossing)]
    positions = rows.groupby('case_id').cumcount() + 1

    # The shortest prefix ends at the first event after the separation.
    selected = rows['timestamp'] > separation_ts
    bounds = positions[selected].groupby(rows['case_id'][selected]).min()
    bounds = bounds.reindex(crossing, fill_value=0)
    bounds = bounds.where(bounds > 0, rows.groupby('case_id').size().reindex(crossing))
    cases = pd.Index(split['case_id'].unique())
    return pd.Series(cases.map(bounds), index=cases).fillna(1).astype(int)


def _longest_prefix_lengths(split: pd.DataFrame, *, window_start: pd.Timestamp) -> pd.Series:
    """Each case's longest scored prefix length, indexed by case: the last prefix ending at or
    before `window_start`, and at most the case length minus 1.

    A prefix ending inside the end window is not scored: only the cases short enough to finish
    before the end of the log run there, so their remaining times would be biased short.
    """
    before_window = (split['timestamp'] <= window_start).groupby(split['case_id']).sum()
    return np.minimum(before_window, split.groupby('case_id').size() - 1)
