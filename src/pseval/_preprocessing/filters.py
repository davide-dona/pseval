import pandas as pd


def case_durations(log: pd.DataFrame) -> pd.Series:
    """The duration of every case in days, first event to last, indexed by case."""
    edges = log.groupby('case_id')['timestamp'].agg(['min', 'max'])
    return (edges['max'] - edges['min']).dt.total_seconds() / 86_400.0


def case_lengths(log: pd.DataFrame) -> pd.Series:
    """The length of every case in events, indexed by case."""
    return log.groupby('case_id').size()


def drop_outlier_cases(
    log: pd.DataFrame, *, max_duration_days: float, max_length: int
) -> pd.DataFrame:
    """Keep the cases running at most `max_duration_days`, first event to last, and holding at
    most `max_length` events.

    A case spanning decades is a broken timestamp rather than a slow process.
    """
    kept = (case_durations(log) <= max_duration_days) & (case_lengths(log) <= max_length)
    return log[log['case_id'].isin(kept.index[kept])]


def drop_cases_starting_late(log: pd.DataFrame, *, window_start: pd.Timestamp) -> pd.DataFrame:
    """Keep the cases starting at or before `window_start`.

    A log is a snapshot: a case still running when it was extracted ends at its last recorded
    event, which would then be scored as the true end of the trace. When `window_start` precedes
    the last event of the log by the longest case duration kept, every case starting by then has
    finished. Selecting on start time rather than on how a case ends keeps the selection
    independent of the scored suffixes.

    Args:
        log: The log, one row per event.
        window_start: The start of the end window, the latest start a kept case may have.

    Returns:
        The rows of the kept cases.
    """
    starts = log.groupby('case_id')['timestamp'].min()
    return log[log['case_id'].map(starts) <= window_start]
