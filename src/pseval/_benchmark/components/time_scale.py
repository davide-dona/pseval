import dataclasses
from typing import ClassVar, Self

from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.components import base
from pseval._log import log as log_lib
from pseval.metrics._signature import embedding as embedding_lib


@dataclasses.dataclass(frozen=True)
class TimeScale(base.Component):
    """The time scale of the signature kernel's path embedding, fitted on train.

    Attributes:
        value: Factor on each `log1p` of an inter-event time in minutes.
    """

    FILE: ClassVar[str] = 'time_scale.json'

    value: float

    @classmethod
    def fit(cls, splits: splits_lib.Splits, protocol: recipe_lib.Protocol) -> Self:
        """Fit the time scale on the longest suffix of every train case.

        A case's longest suffix follows its first event, since every prefix holds at least one
        event, so its inter-event times are all measured from a real preceding event.

        Args:
            splits: The three splits, of which only train is read.
            protocol: The protocol, which the time scale does not depend on.

        Returns:
            TimeScale: The fitted time scale.
        """
        train = splits.train
        minutes = [
            train.suffix_inter_event_minutes(
                log_lib.PrefixRef(case_id=log_lib.CaseId(case_id), length=1)
            )
            for case_id in train.case_ids()
        ]
        return cls(value=embedding_lib.fit_time_scale(minutes))
