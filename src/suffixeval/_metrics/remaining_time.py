from suffixeval._log import case as case_lib


def remaining_days(suffix: case_lib.Suffix) -> float:
    """Return how long a suffix lasts, from the prefix's last event to its own last event.

    Args:
        suffix: The suffix, predicted or observed.

    Returns:
        float: The sum of its inter-event times in days, zero for an empty suffix.
    """
    minutes_per_day = 1440.0
    return float(suffix.inter_event_minutes.sum()) / minutes_per_day
