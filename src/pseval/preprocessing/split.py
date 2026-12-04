import dataclasses

import numpy as np
import pandas as pd

from pseval import log as log_lib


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
    return log.assign(**{'inter_event_minutes': minutes})


@dataclasses.dataclass(frozen=True)
class OutOfTimeSplit:
    """A log split out of time, every split the rows of some cases of the log with the
    `log_lib.SHORTEST_PREFIX_LENGTH` column added.

    Attributes:
        train: The cases finished before the separation and not drawn for validation, every
            prefix scored.
        validation: A seeded random sample of the cases finished before the separation, every
            prefix scored.
        test: The cases still running at the separation. On a case started before the separation
            the shortest scored prefix is the first reaching past it, on every other case 1.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def out_of_time_split(
    log: pd.DataFrame, *, validation_fraction: float, test_fraction: float, seed: int
) -> OutOfTimeSplit:
    """Split a log out of time into train and test, and sample validation from train.

    Cases are ranked by start time, ties broken by case id. The separation is the start of the
    case at the `1 - test_fraction` quantile of that ranking. Train keeps the cases finished
    before it, test the cases still running at it, and validation is a seeded random sample of
    whole train cases.

    Args:
        log: The filtered log, sorted by case start and then by timestamp.
        validation_fraction: Fraction of all cases drawn from the train cases for validation.
        test_fraction: Fraction of all cases the separation time is placed at.
        seed: Seed choosing the validation cases.

    Returns:
        The three splits, each with its shortest scored prefix lengths.
    """
    # Get the start and stop timestamps of every case, indexed by case id in sorted order.
    edges = log.groupby('case_id')['timestamp'].agg(['min', 'max'])
    stops_ts = edges['max']
    # Rank the cases by start, the stable sort breaking ties by case id.
    ranked = edges['min'].sort_values(kind='mergesort')

    # The first test case is the one ranked at the `1 - test_fraction` quantile of starts.
    first_test_case = int(len(ranked) * (1 - test_fraction))
    separation_ts = ranked.values[first_test_case]

    # The train cases are those finishing before the first test case's start
    train_cases = stops_ts.index[stops_ts.values < separation_ts]
    train = log[log['case_id'].isin(train_cases)].assign(**{log_lib.SHORTEST_PREFIX_LENGTH: 1})

    # The test cases are those still running at the separation, including the crossing ones
    # ranked before the first test case.
    test_cases = stops_ts.index[stops_ts.values >= separation_ts]
    # Avoid evaluating the prefixes of a trace that started before the separation,
    # since they would be predicted with training data from their future.
    crossing = test_cases.difference(ranked.index[first_test_case:])
    test = log[log['case_id'].isin(test_cases)]
    shortest_prefix_lengths = _shortest_prefix_lengths(
        split=test, separation_ts=separation_ts, crossing=crossing
    )
    test = test.assign(
        **{log_lib.SHORTEST_PREFIX_LENGTH: test['case_id'].map(shortest_prefix_lengths)}
    )

    # The validation cases are a seeded random sample of the train cases.
    validation_share = validation_fraction / (1 - test_fraction)
    train_cases = train['case_id'].unique()
    rng = np.random.default_rng(seed)
    validation_cases = rng.choice(
        train_cases, size=int(len(train_cases) * validation_share), replace=False
    )
    return OutOfTimeSplit(
        # The remaining train cases are those not drawn for validation
        train=train[~train['case_id'].isin(validation_cases)],
        validation=train[train['case_id'].isin(validation_cases)],
        test=test,
    )


def _shortest_prefix_lengths(
    split: pd.DataFrame, *, separation_ts: np.datetime64, crossing: pd.Index
) -> pd.Series:
    """Each case's shortest scored prefix length, indexed by case: on the crossing cases the
    first prefix reaching past the separation, and 1 on every other case."""
    rows = split[split['case_id'].isin(crossing)]
    positions = rows.groupby('case_id').cumcount() + 1

    # The shortest prefix ends at the first event after the separation, or is 1 if none is.
    selected = rows['timestamp'].values > separation_ts
    bounds = positions[selected].groupby(rows['case_id'][selected]).min()
    cases = pd.Index(split['case_id'].unique())
    return pd.Series(cases.map(bounds), index=cases).fillna(1).astype(int)
