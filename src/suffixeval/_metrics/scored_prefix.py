import dataclasses

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._model import answers as answers_lib


@dataclasses.dataclass(frozen=True, eq=False)
class ScoredPrefix[A: answers_lib.Answer]:
    """A model's answer for one prefix, with what the log observed: everything a metric may
    read of the prefix.

    Attributes:
        answer: What the model returned for the prefix.
        prefix_activities: `[P]` the activity name of each prefix event, `P` being the prefix
            length.
        observed: The suffix the log holds after the prefix.
    """

    answer: A
    prefix_activities: np.ndarray
    observed: case_lib.Suffix
