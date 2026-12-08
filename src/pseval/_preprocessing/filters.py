from collections.abc import Sequence

import numpy as np

from pseval._preprocessing import timed_case


def drop_outlier_cases(
    cases: Sequence[timed_case.TimedCase], *, max_duration_days: float, max_length: int
) -> list[timed_case.TimedCase]:
    """Keep the cases running at most `max_duration_days`, first event to last, and holding at
    most `max_length` events.

    A case spanning decades is a broken timestamp rather than a slow process.
    """
    return [
        case
        for case in cases
        if case.duration_days <= max_duration_days and len(case) <= max_length
    ]


def drop_cases_starting_late(
    cases: Sequence[timed_case.TimedCase], *, window_start: np.datetime64
) -> list[timed_case.TimedCase]:
    """Keep the cases starting at or before `window_start`.

    A log is a snapshot: a case still running when it was extracted ends at its last recorded
    event, which would then be scored as the true end of the trace. When `window_start` precedes
    the last event of the log by the longest case duration kept, every case starting by then has
    finished. Selecting on start time rather than on how a case ends keeps the selection
    independent of the scored suffixes.

    Args:
        cases: The cases.
        window_start: The start of the end window, the latest start a kept case may have.

    Returns:
        The kept cases.
    """
    return [case for case in cases if case.start <= window_start]
