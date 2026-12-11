import dataclasses

import numpy as np

from pseval._log import case as case_lib
from pseval._model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class ScoredPrefix:
    """A model's forecast for one prefix, with what the log observed: everything a metric may
    read of the prefix.

    Attributes:
        forecast: The model's `K` samples for the prefix.
        prefix_activities: `[P]` the activity name of each prefix event, `P` being the prefix
            length.
        observed: The suffix the log holds after the prefix.
    """

    forecast: forecast_lib.Forecast
    prefix_activities: np.ndarray
    observed: case_lib.Suffix
