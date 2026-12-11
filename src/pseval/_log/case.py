import dataclasses
import functools
from collections.abc import Mapping
from typing import Any, NewType

import numpy as np

# The id of a case, unique within a log.
CaseId = NewType('CaseId', str)


@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """One case of a log and its events, in time order.

    Every event array is `[L]` and read-only.

    Attributes:
        case_id: The case's id, unique within its log.
        timestamps: `[L]` the time of each event as naive UTC `datetime64[ns]`, in order.
        activities: `[L]` the activity name of each event.
        resources: `[L]` the resource of each event, None where the original log gives none.
        attributes: The case attributes of the original log, by their original names.
        event_attributes: Every other event column of the original log, by its original name.
    """

    case_id: CaseId
    timestamps: np.ndarray
    activities: np.ndarray
    resources: np.ndarray
    attributes: Mapping[str, Any]
    event_attributes: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        for name in ('timestamps', 'activities', 'resources'):
            object.__setattr__(self, name, _read_only(getattr(self, name)))
        object.__setattr__(self, 'attributes', dict(self.attributes))
        object.__setattr__(
            self,
            'event_attributes',
            {name: _read_only(column) for name, column in self.event_attributes.items()},
        )

    def __len__(self) -> int:
        """How many events the case holds."""
        return len(self.activities)

    @property
    def start(self) -> np.datetime64:
        """The time of the case's first event."""
        return self.timestamps[0]

    @property
    def stop(self) -> np.datetime64:
        """The time of the case's last event."""
        return self.timestamps[-1]

    @functools.cached_property
    def inter_event_minutes(self) -> np.ndarray:
        """`[L]` float64 minutes before each event, from the previous one, zero at the first.

        Each is one division of the integer gap by a minute, correctly rounded for any gap under
        2**53 ticks, about 104 days at nanosecond resolution. Read-only.
        """
        minutes = np.diff(self.timestamps) / np.timedelta64(1, 'm')
        return _read_only(np.concatenate([[0.0], minutes]))

    def prefix(self, length: int) -> 'Prefix':
        """The first `length` events of the case, with its case fields.

        The prefix holds copies, so nothing past its last event is reachable from it.

        Args:
            length: The number of events, from 1 to the case length.

        Returns:
            Prefix: The prefix.
        """
        return Case(
            case_id=self.case_id,
            timestamps=self.timestamps[:length].copy(),
            activities=self.activities[:length].copy(),
            resources=self.resources[:length].copy(),
            attributes=self.attributes,
            event_attributes={
                name: column[:length].copy() for name, column in self.event_attributes.items()
            },
        )

    def suffix(self, length: int) -> 'Suffix':
        """The events after the first `length` ones.

        Args:
            length: The length of the prefix the suffix follows.

        Returns:
            Suffix: The activities and inter-event minutes of the remaining events.
        """
        return Suffix(
            activities=self.activities[length:],
            inter_event_minutes=self.inter_event_minutes[length:],
        )


# The first events of a case, everything a model may see when it continues it.
Prefix = Case


@dataclasses.dataclass(frozen=True, eq=False)
class Suffix:
    """A run of events after a prefix, in log units.

    Attributes:
        activities: `[L]` the activity name of each event.
        inter_event_minutes: `[L]` float64 minutes before each activity, from the previous event
            and, for the first, from the last prefix event.
    """

    activities: np.ndarray
    inter_event_minutes: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, 'activities', np.asarray(self.activities, dtype=object))
        object.__setattr__(
            self, 'inter_event_minutes', np.asarray(self.inter_event_minutes, dtype=np.float64)
        )

    def __len__(self) -> int:
        return len(self.activities)


def _read_only(column: np.ndarray) -> np.ndarray:
    """A read-only view of an event column, leaving the caller's array writable."""
    view = np.asarray(column).view()
    view.flags.writeable = False
    return view
