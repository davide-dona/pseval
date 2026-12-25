import dataclasses

from suffixeval._log import log as log_lib
from suffixeval._model import answers as answers_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Prediction:
    """The one suffix a model predicts for a prefix.

    Attributes:
        prefix_ref: The prefix the suffix continues.
        suffix: The predicted suffix.
    """

    prefix_ref: log_lib.PrefixRef
    suffix: answers_lib.PredictedSuffix

    @property
    def suffixes(self) -> tuple[answers_lib.PredictedSuffix]:
        """The predicted suffix alone, as a sequence."""
        return (self.suffix,)
