import dataclasses

import numpy as np

from pseval._log import case as case_lib
from pseval._model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class ForecastPair:
    """A model's forecast for one prefix, paired with what the log observed after it.

    Everything a metric may read of one prefix.

    Attributes:
        forecast: The model's `K` samples for the prefix.
        prefix: `[P]` the activity name of each prefix event, `P` being the prefix length.
        observed: The suffix the log holds after the prefix.
    """

    forecast: forecast_lib.Forecast
    prefix: np.ndarray
    observed: case_lib.Suffix
