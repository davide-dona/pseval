import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from pseval._log import case as case_lib
from pseval._task import recipe as recipe_lib


@dataclasses.dataclass(frozen=True, eq=False)
class TimedCase:
    """One case of an original log while preprocessing still needs its event timestamps.

    Attributes:
        case_id: The case's id.
        case_start: The naive UTC timestamp of the case's first event.
        attributes: The case attributes, by their original names.
        timestamps: `[L]` the time of each event, in order, as naive UTC `datetime64`, which
            every filter and the split compare.
        activities: `[L]` the activity name of each event.
        resources: `[L]` the resource of each event, NaN where the original log gives none.
        event_attributes: Every other event column, by its original name, each `[L]`.
    """

    case_id: case_lib.CaseId
    case_start: pd.Timestamp
    attributes: Mapping[str, Any]
    timestamps: np.ndarray
    activities: np.ndarray
    resources: np.ndarray
    event_attributes: Mapping[str, np.ndarray]

    def __len__(self) -> int:
        """How many events the case holds."""
        return len(self.timestamps)

    @property
    def start(self) -> np.datetime64:
        """The time of the case's first event."""
        return self.timestamps[0]

    @property
    def stop(self) -> np.datetime64:
        """The time of the case's last event."""
        return self.timestamps[-1]

    @property
    def duration_days(self) -> float:
        """The days from the case's first event to its last."""
        return float((self.stop - self.start) / np.timedelta64(1, 'D'))

    def to_case(self) -> case_lib.Case:
        """The case without its timestamps, each event's time kept as its inter-event minutes.

        Returns:
            case_lib.Case: The case, its `inter_event_minutes` zero at its first event.
        """
        # One division of exact integer ticks, correctly rounded for gaps under 2**53 ticks.
        minutes = np.diff(self.timestamps) / np.timedelta64(1, 'm')
        return case_lib.Case(
            case_id=self.case_id,
            case_start=self.case_start,
            activities=self.activities,
            resources=self.resources,
            inter_event_minutes=np.concatenate([[0.0], minutes]),
            attributes=self.attributes,
            event_attributes=self.event_attributes,
        )


def cases_of(log: pd.DataFrame, source: recipe_lib.Source) -> list[TimedCase]:
    """Gather the rows of an original log into its cases.

    Each case's events are put in time order by a stable sort, so events sharing a timestamp keep
    the order the log gave them, which is the order prefix lengths count events in.

    Args:
        log: The log as read, one row per event, its timestamps parsed into naive UTC.
        source: How the log was read, naming its structural and case columns.

    Returns:
        list[TimedCase]: The cases, in order of first appearance in the log.
    """
    times = log[source.timestamp_column].to_numpy()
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
        TimedCase(
            case_id=case_lib.CaseId(case_id),
            case_start=pd.Timestamp(times[case_rows[0]]),
            attributes=case_attributes,
            timestamps=times[case_rows],
            activities=activities[case_rows],
            resources=resources[case_rows],
            event_attributes={name: column[case_rows] for name, column in event_attributes.items()},
        )
        for case_id, case_attributes, case_rows in zip(case_ids, attributes, rows, strict=True)
    ]
