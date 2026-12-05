import enum
import functools
import json
import pathlib
from typing import Self

import numpy as np

from pseval import provenance as provenance_lib
from pseval.benchmark import calibration as calibration_lib
from pseval.benchmark import hub
from pseval.benchmark import recipe as recipe_lib
from pseval.log import log as log_lib
from pseval.log import store as log_store


class _File(enum.StrEnum):
    """The files of a benchmark directory, each valued by its name. The benchmark digest covers
    exactly these."""

    TRAIN = 'train.parquet'
    VALIDATION = 'validation.parquet'
    TEST = 'test.parquet'
    CALIBRATION = 'calibration.json'
    DECLARE = 'declare.json'
    RECIPE = 'recipe.json'
    BENCHMARK = 'benchmark.json'


class Benchmark:
    """One benchmark, holding its splits, calibration, recipe, and sample length cap."""

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory, as `write` lays it out.
        """
        self._directory = directory
        self._recipe = recipe_lib.Recipe.load(directory / _File.RECIPE)
        fields = json.loads((directory / _File.BENCHMARK).read_text())
        self._max_suffix_length = int(fields['max_suffix_length'])
        self._digest = provenance_lib.digest_files(directory / file for file in _File)
        self._calibration = calibration_lib.Calibration.load(
            path=directory / _File.CALIBRATION,
            declare=directory / _File.DECLARE,
        )

    @classmethod
    def from_hub(cls, name: str) -> Self:
        """Load a benchmark published on the Hugging Face Hub. If already downloaded,
        read it from the local cache.

        Args:
            name: The benchmark's name, such as `'sepsis'`.

        Returns:
            Benchmark: The published benchmark.

        Raises:
            ValueError: If the Hub holds no benchmark named `name`, or the download holds
                another benchmark or files other than a benchmark's.
        """
        directory = hub.download_benchmark(name)
        files = {path.name for path in directory.iterdir()}
        layout = {str(file) for file in _File}
        if files != layout:
            raise ValueError(
                f'The {name!r} download holds the files {sorted(files)}, not {sorted(layout)}'
            )
        benchmark = cls(directory)
        if benchmark.recipe.name != name:
            raise ValueError(f'The {name!r} download holds the {benchmark.recipe.name!r} benchmark')
        return benchmark

    @classmethod
    def from_directory(cls, directory: str | pathlib.Path) -> Self:
        """Load a benchmark from a local directory.

        Args:
            directory: The benchmark directory.

        Returns:
            Benchmark: The benchmark the directory holds.
        """
        return cls(pathlib.Path(directory))

    @property
    def directory(self) -> pathlib.Path:
        return self._directory

    @property
    def recipe(self) -> recipe_lib.Recipe:
        """The recipe the benchmark was built from: its name, how its log was read, and protocol."""
        return self._recipe

    @property
    def digest(self) -> provenance_lib.Digest:
        """The identity every generations and scores file of this benchmark names."""
        return self._digest

    @property
    def max_suffix_length(self) -> int:
        """The most events a sample may hold: the longest suffix a case of the benchmark has.

        A prefix holds at least one event, so this is the longest case over the three splits
        minus one, stored when the benchmark is written. It is read off the test split too, but
        only this integer leaves it.
        """
        return self._max_suffix_length

    @property
    def calibration(self) -> calibration_lib.Calibration:
        """The calibration fitted on train."""
        return self._calibration

    @functools.cached_property
    def train(self) -> log_lib.Log:
        return log_store.read(self._directory / _File.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        return log_store.read(self._directory / _File.VALIDATION)


def write(
    directory: pathlib.Path,
    *,
    recipe: recipe_lib.Recipe,
    train: log_lib.Log,
    validation: log_lib.Log,
    test: log_lib.Log,
    calibration: calibration_lib.Calibration,
) -> Benchmark:
    """Write a benchmark directory.

    Args:
        directory: The benchmark directory to create, which `Benchmark.from_directory` opens.
        recipe: The recipe the benchmark is built from.
        train: The train split.
        validation: The validation split.
        test: The test split.
        calibration: The calibration fitted on train.

    Returns:
        Benchmark: The benchmark just written.

    Raises:
        FileExistsError: If `directory` exists.
        ValueError: If a case column takes the name of a column the split format adds.
    """
    for log in (train, validation, test):
        log_store.check_case_columns(log.cases().columns)
    directory.mkdir(parents=True)
    for file, log in (
        (_File.TRAIN, train),
        (_File.VALIDATION, validation),
        (_File.TEST, test),
    ):
        log_store.write(log=log, path=directory / file)
    calibration.save(
        path=directory / _File.CALIBRATION,
        declare=directory / _File.DECLARE,
    )
    recipe.save(directory / _File.RECIPE)
    # A prefix holds at least one event, so the longest suffix is the longest case minus one.
    lengths = np.concatenate([np.diff(log.case_offsets()) for log in (train, validation, test)])
    fields = {'max_suffix_length': int(lengths.max()) - 1}
    (directory / _File.BENCHMARK).write_text(json.dumps(fields, indent=2, sort_keys=True) + '\n')
    return Benchmark(directory)


# A free function, not a property: `Benchmark` exposes only the splits a model author may use, so
# the test split stays out of the API they hold.
def read_test_split(benchmark: Benchmark) -> log_lib.Log:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        log_lib.Log: The test split, whose `prefix_refs` are the prefixes a model is asked about
        and scored on.
    """
    return log_store.read(benchmark.directory / _File.TEST)
