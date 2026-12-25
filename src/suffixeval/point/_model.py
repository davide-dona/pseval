from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from suffixeval._log import case as case_lib
from suffixeval.point import _prediction as prediction_lib


@runtime_checkable
class SuffixModel(Protocol):
    """A model that predicts one suffix for each of a batch of observed prefixes."""

    def predict(self, prefixes: Sequence[case_lib.Prefix]) -> list[prediction_lib.Prediction]:
        """Predict the suffix of each of a batch of observed prefixes.

        Args:
            prefixes: The observed prefixes.

        Returns:
            list[prediction_lib.Prediction]: Prediction `i` answers `prefixes[i]`, named by
            `PrefixRef.of(prefixes[i])`.
        """
        ...
