import dataclasses
import functools
import pathlib
from typing import ClassVar, Self

import numpy as np
import pandas as pd

from pseval import _artifact as artifact
from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.components import base

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True)
class Vocabulary(base.Component):
    """The activity names scoring tells apart, read off the train split.

    Attributes:
        names: The train activities, sorted, then `UNK`. Any other activity, observed or sampled,
            is scored as `UNK`.
    """

    FILE: ClassVar[str] = 'vocabulary.json'

    names: tuple[str, ...]

    @classmethod
    def fit(cls, splits: splits_lib.Splits, protocol: recipe_lib.Protocol) -> Self:
        """Read the vocabulary off the train split.

        Args:
            splits: The three splits, of which only train is read.
            protocol: The protocol, which the vocabulary does not depend on.

        Returns:
            Vocabulary: The train activities and `UNK`.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        activities = set(splits.train.activities().tolist())
        if UNK in activities:
            raise ValueError(f'The train split holds an activity named {UNK}')
        return cls(names=(*sorted(activities), UNK))

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        # JSON reads `names` back as a list.
        return cls(names=tuple(artifact.read_json(path)['names']))

    @functools.cached_property
    def _index(self) -> pd.Index:
        """The names, hashed for vectorized lookup."""
        return pd.Index(self.names)

    def encode(self, names: np.ndarray) -> np.ndarray:
        """Code activity names by their position in the vocabulary, those outside it as `UNK`.

        Args:
            names: `[N]` activity names, such as a prefix, an observed suffix, or samples.

        Returns:
            np.ndarray: `[N]` int64 code of each name, its index in `names`. A code is a
            signature kernel axis and a letter of the alphabet the Declare checker reads.
        """
        codes = self._index.get_indexer(names).astype(np.int64)
        # `UNK` is the last name, and `get_indexer` marks every other name with -1.
        codes[codes < 0] = len(self.names) - 1
        return codes
