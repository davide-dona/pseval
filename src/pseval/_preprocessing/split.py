from collections.abc import Mapping, Sequence

import numpy as np

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._preprocessing import timed_case
from pseval._task import splits as splits_lib


def sort_cases(cases: Sequence[timed_case.TimedCase]) -> list[timed_case.TimedCase]:
    """Order cases by start time, ties broken by case id."""
    by_id = sorted(cases, key=lambda case: case.case_id)
    # A stable sort by start keeps cases starting together in case id order.
    order = np.argsort([case.start for case in by_id], kind='stable')
    return [by_id[index] for index in order.tolist()]


def out_of_time_split(
    cases: Sequence[timed_case.TimedCase],
    *,
    validation_fraction: float,
    test_fraction: float,
    window_start: np.datetime64,
) -> splits_lib.Splits:
    """Split cases out of time into train and test, and slice validation off the end of train.

    The separation is the start of the case at the `1 - test_fraction` quantile of the cases.
    Train keeps the cases finished before it, test the cases still running at it, and validation
    the latest-starting `validation_fraction` of the train cases.

    Args:
        cases: The filtered cases, sorted by `sort_cases`, every case starting at or before
            `window_start`.
        validation_fraction: Fraction of the train cases moved to validation.
        test_fraction: Fraction of the cases the separation time is placed at.
        window_start: The start of the end window, which no scored test prefix ends after.

    Returns:
        The three splits, each with its scored prefix lengths. Every train and validation prefix
        is scored. A test prefix is scored when it ends at or before `window_start` and, on a case
        started before the separation, after the separation.
    """
    # The first test case is the one ranked at the `1 - test_fraction` quantile of starts.
    first_test_case = int(len(cases) * (1 - test_fraction))
    separation = cases[first_test_case].start

    # The train cases are those finishing before the separation, the validation cases the
    # latest-starting of them.
    finished = [case for case in cases if case.stop < separation]
    num_train = len(finished) - int(len(finished) * validation_fraction)

    # The test cases are those still running at the separation, including the crossing ones
    # ranked before the first test case.
    test = {}
    for rank, case in enumerate(cases):
        if case.stop >= separation:
            crossing = rank < first_test_case
            test[case.case_id] = _scored_test_prefix_lengths(
                case,
                separation=separation if crossing else None,
                window_start=window_start,
            )
    return splits_lib.Splits(
        train=_log(finished[:num_train]),
        validation=_log(finished[num_train:]),
        test=_log([case for case in cases if case.case_id in test], scored_prefix_lengths=test),
    )


def _scored_test_prefix_lengths(
    case: timed_case.TimedCase, *, separation: np.datetime64 | None, window_start: np.datetime64
) -> range:
    """The scored prefix lengths of a test case.

    On a crossing case, given its `separation`, a prefix ending before the separation would be
    predicted with training data from its future, so the shortest scored prefix is the first
    reaching past it. One ending exactly at the separation has no event past it, so it gets its
    own length, which leaves it no scored prefix. Every other case starts at 1.

    A prefix ending inside the end window, after `window_start`, is not scored: only the cases
    short enough to finish before the end of the log run there, so their remaining times would be
    biased short. The longest is at most the case length minus 1.
    """
    shortest = 1
    if separation is not None:
        # The events at or before the separation, the first past it being the next one.
        before_separation = int(np.count_nonzero(case.timestamps <= separation))
        shortest = min(before_separation + 1, len(case))
    longest = min(int(np.count_nonzero(case.timestamps <= window_start)), len(case) - 1)
    return range(shortest, longest + 1)


def _log(
    cases: Sequence[timed_case.TimedCase],
    *,
    scored_prefix_lengths: Mapping[case_lib.CaseId, range] | None = None,
) -> log_lib.Log:
    """Turn cases into a `Log` of cases holding no event timestamp.

    Without scored prefix lengths, every prefix of a case is scored: from 1 to its length minus 1.
    """
    if scored_prefix_lengths is None:
        scored_prefix_lengths = {case.case_id: range(1, len(case)) for case in cases}
    return log_lib.Log(
        cases=[case.to_case() for case in cases], scored_prefix_lengths=scored_prefix_lengths
    )
