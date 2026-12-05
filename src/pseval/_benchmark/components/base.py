import dataclasses
import pathlib
from typing import Any, ClassVar, Self

from pseval import _artifact as artifact
from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib

# Every component, by file name, in definition order. Defining a `Component` subclass with a file
# name adds it.
REGISTRY: dict[str, type['Component']] = {}


class Component:
    """One file of a benchmark directory, fitted on the splits, which saves and loads itself.

    A subclass is a dataclass, stored by default as the JSON of its fields.

    Attributes:
        FILE: The component's file name inside a benchmark directory.
    """

    FILE: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register a subclass that names its file.

        Raises:
            ValueError: If another component already has the subclass's file name.
        """
        super().__init_subclass__(**kwargs)
        if 'FILE' not in cls.__dict__:
            return
        if cls.FILE in REGISTRY:
            raise ValueError(f'Two components are stored in {cls.FILE}')
        REGISTRY[cls.FILE] = cls

    @classmethod
    def fit(cls, splits: splits_lib.Splits, protocol: recipe_lib.Protocol) -> Self:
        """Fit the component on the splits.

        A component fitted on train reads `splits.train` alone.

        Args:
            splits: The three splits.
            protocol: The protocol, setting any constant the fit needs.

        Returns:
            Component: The fitted component.
        """
        raise NotImplementedError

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
