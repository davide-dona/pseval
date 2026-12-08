import dataclasses
import functools
from typing import Self

import numpy as np

from pseval._log import log as log_lib

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True)
class Vocabulary:
    """The activity names scoring tells apart, read off the train split.

    Attributes:
        names: The train activities, sorted, then `UNK`. Any other activity, observed or sampled,
            is coded as `UNK`.
    """

    names: tuple[str, ...]

    @classmethod
    def fit(cls, train: log_lib.Log) -> Self:
        """Read the vocabulary off the train split.

        Args:
            train: The train split.

        Returns:
            Vocabulary: The train activities and `UNK`.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        activities = {name for case in train.cases for name in case.activities.tolist()}
        if UNK in activities:
            raise ValueError(f'The train split holds an activity named {UNK}')
        return cls(names=(*sorted(activities), UNK))

    @functools.cached_property
    def _codes(self) -> dict[str, int]:
        """The code of each name, its position in `names`."""
        return {name: code for code, name in enumerate(self.names)}

    def encode(self, names: np.ndarray) -> np.ndarray:
        """Code activity names by their position in the vocabulary, those outside it as `UNK`.

        Args:
            names: `[N]` activity names, such as a prefix, an observed suffix, or a sample.

        Returns:
            np.ndarray: `[N]` int64 code of each name, its index in `names`. A code is a
            signature kernel axis and a letter of the alphabet the Declare checker reads.
        """
        # `UNK` is the last name.
        unknown = len(self.names) - 1
        return np.fromiter((self._codes.get(name, unknown) for name in names), np.int64, len(names))
