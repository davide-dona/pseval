import dataclasses
import enum
import pathlib

from pseval._log import log as log_lib
from pseval._log import store as log_store


class Split(enum.StrEnum):
    """The three splits of a benchmark, each valued by its file name."""

    TRAIN = 'train.parquet'
    VALIDATION = 'validation.parquet'
    TEST = 'test.parquet'


@dataclasses.dataclass(frozen=True)
class Splits:
    """The three splits of a benchmark, every split some whole cases with their shortest scored
    prefix lengths.

    Attributes:
        train: The cases a model learns from, and every protocol state is fitted on.
        validation: The cases a model author selects a model on.
        test: The cases a model is scored on.
    """

    train: log_lib.Log
    validation: log_lib.Log
    test: log_lib.Log

    def __post_init__(self) -> None:
        """
        Raises:
            ValueError: If a case column takes the name of a column the split format adds.
        """
        for log in (self.train, self.validation, self.test):
            log_store.check_case_columns(log.cases().columns)

    def save(self, directory: pathlib.Path) -> None:
        """Write each split into a benchmark directory, under its `Split` file name.

        Args:
            directory: The benchmark directory.
        """
        logs = {Split.TRAIN: self.train, Split.VALIDATION: self.validation, Split.TEST: self.test}
        for split, log in logs.items():
            log_store.write(log=log, path=directory / split)


def read(directory: pathlib.Path, split: Split) -> log_lib.Log:
    """Read one split of a benchmark directory.

    Args:
        directory: The benchmark directory.
        split: The split to read.

    Returns:
        log_lib.Log: The split.
    """
    return log_store.read(directory / split)
