import dataclasses
import pathlib
from typing import ClassVar, Self

from pseval import _artifact as artifact
from pseval._benchmark import recipe as recipe_lib
from pseval._log import log as log_lib


class Component:
    """One file of a benchmark directory, which saves and loads itself.

    A subclass is a dataclass, stored by default as the JSON of its fields.

    Attributes:
        FILE: The component's file name inside a benchmark directory.
    """

    FILE: ClassVar[str]

    def save(self, path: pathlib.Path) -> None:
        """Write the component to `path`.

        Args:
            path: The destination file.
        """
        artifact.write_json(path=path, payload=dataclasses.asdict(self))

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a component written by `save`.

        Args:
            path: The component's file.

        Returns:
            Component: The stored component.
        """
        return cls(**artifact.read_json(path))


class TrainComponent(Component):
    """A component fitted on the train split alone."""

    @classmethod
    def fit(cls, train: log_lib.Log, protocol: recipe_lib.Protocol) -> Self:
        """Fit the component on the train split.

        Args:
            train: The train split, the only data the fit reads.
            protocol: The protocol, setting any constant the fit needs.

        Returns:
            TrainComponent: The fitted component.
        """
        raise NotImplementedError
