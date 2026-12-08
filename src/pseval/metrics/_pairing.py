import dataclasses

from pseval._log import case as case_lib
from pseval._model import forecast as forecast_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Pairing:
    """One prefix, a model's samples for it, and the observed suffix they are scored against.

    Attributes:
        prefix: The prefix the suffixes continue.
        forecast: The model's `K` samples.
        observed: The suffix the log holds after the prefix.
    """

    prefix: case_lib.Prefix
    forecast: forecast_lib.Forecast
    observed: case_lib.Suffix
