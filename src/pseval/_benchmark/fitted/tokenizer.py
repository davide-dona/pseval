import dataclasses
import functools
from typing import Self

import numpy as np
import pandas as pd

from pseval._log import log as log_lib

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True)
class Tokenizer:
    """Codes activity names by the train activities, the names scoring tells apart.

    Attributes:
        vocabulary: The train activities, sorted, then `UNK`. Any other activity, observed or
            sampled, is coded as `UNK`.
    """

    vocabulary: tuple[str, ...]

    @classmethod
    def fit(cls, train: log_lib.Log) -> Self:
        """Read the vocabulary off the train split.

        Args:
            train: The train split.

        Returns:
            Tokenizer: The tokenizer of the train activities and `UNK`.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        activities = set(train.activities().tolist())
        if UNK in activities:
            raise ValueError(f'The train split holds an activity named {UNK}')
        return cls(vocabulary=(*sorted(activities), UNK))

    @functools.cached_property
    def _index(self) -> pd.Index:
        """The vocabulary, hashed for vectorized lookup."""
        return pd.Index(self.vocabulary)

    def encode(self, names: np.ndarray) -> np.ndarray:
        """Code activity names by their position in the vocabulary, those outside it as `UNK`.

        Args:
            names: `[N]` activity names, such as a prefix, an observed suffix, or samples.

        Returns:
            np.ndarray: `[N]` int64 code of each name, its index in `vocabulary`. A code is a
            signature kernel axis and a letter of the alphabet the Declare checker reads.
        """
        codes = self._index.get_indexer(names).astype(np.int64)
        # `UNK` is the last name, and `get_indexer` marks every other name with -1.
        codes[codes < 0] = len(self.vocabulary) - 1
        return codes
