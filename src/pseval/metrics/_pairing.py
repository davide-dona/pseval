import dataclasses

import numpy as np

from pseval._log import case as case_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Pairing:
    """A model's samples for one prefix, with the case they are scored against.

    The prefix is the first `forecast.prefix_ref.length` events of `case`, and the observed suffix
    is every event after them.

    Attributes:
        case: The case the prefix is taken from.
        forecast: The model's `K` samples for the prefix.
    """

    case: case_lib.Case
    forecast: forecast_lib.Forecast

    @property
    def prefix_ref(self) -> log_lib.PrefixRef:
        """The prefix the samples continue."""
        return self.forecast.prefix_ref

    @property
    def prefix_activities(self) -> np.ndarray:
        """`[P]` the activity name of each prefix event, a read-only view of the case."""
        return self.case.activities[: self.prefix_ref.length]

    @property
    def observed(self) -> case_lib.Suffix:
        """The suffix the log holds after the prefix."""
        return self.case.suffix(self.prefix_ref.length)
