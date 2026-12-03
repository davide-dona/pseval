import dataclasses
import functools
from collections.abc import Iterable
from typing import Self

from pseval import data

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True)
class Vocabulary:
    """The activity names the scorer tells apart, read off the train split.

    Attributes:
        names: The train activities, sorted, then `UNK`. Any other activity, observed or sampled,
            is scored as `UNK`.
    """

    names: tuple[str, ...]

    @classmethod
    def fit(cls, train: data.Log) -> Self:
        """Read the vocabulary off the train split.

        Args:
            train: The train split.

        Returns:
            Vocabulary: The train activities and `UNK`.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        activities = set(train.activities().tolist())
        if UNK in activities:
            raise ValueError(f'The train split holds an activity named {UNK}')
        return cls(names=(*sorted(activities), UNK))

    @functools.cached_property
    def axes(self) -> dict[str, int]:
        """Each vocabulary name to its index, its signature kernel axis."""
        return {name: index for index, name in enumerate(self.names)}

    def known(self, names: Iterable[str]) -> tuple[str, ...]:
        """Map activity names outside the vocabulary to `UNK`.

        Args:
            names: Activity names, such as a prefix, an observed suffix, or a sample.

        Returns:
            tuple[str, ...]: The names in order, those outside the vocabulary as `UNK`.
        """
        return tuple(name if name in self.axes else UNK for name in names)
