import dataclasses
from typing import ClassVar, Self

import numpy as np

from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark.components import base
from pseval._log import log as log_lib


@dataclasses.dataclass(frozen=True)
class TimeScale(base.TrainComponent):
    """The time scale of the signature kernel's path embedding, fitted on train.

    Attributes:
        value: Factor on each `log1p` of an inter-event time in minutes.
    """

    FILE: ClassVar[str] = 'time_scale.json'

    value: float

    @classmethod
    def fit(cls, train: log_lib.Log, protocol: recipe_lib.Protocol) -> Self:
        """Fit the time scale as the inverse mean `log1p` of the train inter-event minutes.

        The mean time step then has the length of an activity step. Each case's first event is
        left out: every prefix holds at least one event, so a suffix never starts there, and its
        minutes are not measured from a preceding event of the case.

        Args:
            train: The train split.
            protocol: The protocol, which the time scale does not depend on.

        Returns:
            TimeScale: The fitted time scale.
        """
        # `case_offsets()[:-1]` is the row of each case's first event.
        minutes = np.delete(train.inter_event_minutes(), train.case_offsets()[:-1])
        return cls(value=1.0 / float(np.log1p(minutes).mean()))
