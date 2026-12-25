import functools
import pathlib
from typing import Self

from suffixeval import _provenance as provenance_lib
from suffixeval._log import log as log_lib
from suffixeval._preprocessing import pipeline
from suffixeval._task import hub
from suffixeval._task import recipe as recipe_lib
from suffixeval._task import splits as splits_lib
from suffixeval._task import statistics as statistics_lib
from suffixeval._task.fitted import declare as declare_lib
from suffixeval._task.fitted import metadata as metadata_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib


def files() -> tuple[str, ...]:
    """The files of a task directory that decide a score, each named by the type that stores it.
    The task digest covers exactly these, so it leaves out the statistics."""
    return (
        *splits_lib.Split,
        recipe_lib.Recipe.FILE,
        metadata_lib.Metadata.FILE,
        declare_lib.DeclareModel.FILE,
    )


class Task:
    """One task: its splits, its recipe, and the state fitted on its train split."""

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The task directory, as `build` lays it out.
        """
        self._directory = directory
        self._recipe = recipe_lib.Recipe.load(directory / recipe_lib.Recipe.FILE)
        self._metadata = metadata_lib.Metadata.load(directory / metadata_lib.Metadata.FILE)
        self._declare_model = declare_lib.DeclareModel.load(
            directory / declare_lib.DeclareModel.FILE
        )
        self._digest = provenance_lib.digest_files(directory / file for file in files())

    @classmethod
    def build(
        cls,
        recipe: recipe_lib.Recipe,
        *,
        log_path: str | pathlib.Path,
        directory: str | pathlib.Path,
    ) -> Self:
        """Build a task directory from an original log.

        Reads, filters, and splits the log, fits the metadata and the Declare model on the train
        split alone, measures the observed conformance of the validation and test splits and the
        statistics of the log, and writes them all.

        Args:
            recipe: The task's name, how to read its log, and its protocol.
            log_path: The original log the task is built from, a CSV file.
            directory: The task directory to create, which `from_directory` opens.

        Returns:
            Task: The task just built.

        Raises:
            FileExistsError: If `directory` exists.
            ValueError: If the log does not match the recipe's `source`, or the train split holds
                an activity named `UNK`.
        """
        log_path, directory = pathlib.Path(log_path), pathlib.Path(directory)

        cases = pipeline.read_original(source=recipe.source, path=log_path)
        splits = pipeline.split_log(
            protocol=recipe.protocol,
            cases=cases,
            max_length=pipeline.length_cutoff(protocol=recipe.protocol, cases=cases),
        )

        declare_model = declare_lib.DeclareModel.fit(train=splits.train, protocol=recipe.protocol)
        metadata = metadata_lib.Metadata.fit(splits=splits, declare_model=declare_model)

        statistics = statistics_lib.Statistics.of(splits, num_original_cases=len(cases))

        directory.mkdir(parents=True)
        splits.save(directory)
        recipe.save(directory / recipe_lib.Recipe.FILE)
        metadata.save(directory / metadata_lib.Metadata.FILE)
        declare_model.save(directory / declare_lib.DeclareModel.FILE)
        statistics.save(directory / statistics_lib.Statistics.FILE)
        return cls(directory)

    @classmethod
    def from_hub(cls, name: str) -> Self:
        """Load a task published on the Hugging Face Hub. If already downloaded,
        read it from the local cache.

        Args:
            name: The task's name, such as `'sepsis'`.

        Returns:
            Task: The published task.

        Raises:
            ValueError: If the Hub holds no task named `name`.
        """
        return cls(hub.download_task(name))

    @classmethod
    def from_directory(cls, directory: str | pathlib.Path) -> Self:
        """Load a task from a local directory.

        Args:
            directory: The task directory.

        Returns:
            Task: The task the directory holds.
        """
        return cls(pathlib.Path(directory))

    @property
    def recipe(self) -> recipe_lib.Recipe:
        """The recipe the task was built from."""
        return self._recipe

    @property
    def digest(self) -> provenance_lib.Digest:
        """A hash of every file of the task that decides a score, so all but its statistics.
        Results are comparable only on equal digests."""
        return self._digest

    @property
    def vocabulary(self) -> vocabulary_lib.Vocabulary:
        """The train activities and `UNK`, which every other activity is coded as."""
        return self._metadata.vocabulary

    @property
    def max_suffix_length(self) -> int:
        """The most events a sample may hold: the longest suffix of a train case."""
        return self._metadata.max_suffix_length

    @property
    def validation_conformance(self) -> float:
        """The share of scored validation prefixes whose case satisfies the Declare model mined on
        train: the reference for a model's conformance sample rate on validation."""
        return self._metadata.validation_conformance

    @property
    def test_conformance(self) -> float:
        """The share of scored test prefixes whose case satisfies the Declare model mined on
        train: the reference for a model's conformance sample rate on test."""
        return self._metadata.test_conformance

    @functools.cached_property
    def statistics(self) -> statistics_lib.Statistics:
        """The statistics of the task's log, such as its size and how differently its cases
        continue after the same prefix.

        Raises:
            FileNotFoundError: If the task was built before tasks held statistics.
        """
        return statistics_lib.Statistics.load(self._directory / statistics_lib.Statistics.FILE)

    @functools.cached_property
    def train(self) -> log_lib.Log:
        """The task's train split."""
        return splits_lib.read(self._directory, splits_lib.Split.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        """The task's validation split."""
        return splits_lib.read(self._directory, splits_lib.Split.VALIDATION)


# Functions rather than properties, so users cannot reach them: they stay out of the public API.


def declare_model(task: Task) -> declare_lib.DeclareModel:
    """The Declare model of a task.

    Args:
        task: The task.

    Returns:
        declare_lib.DeclareModel: The model mined on the train split.
    """
    return task._declare_model


def time_scale(task: Task) -> float:
    """The time scale of a task's signature kernel path embedding.

    Args:
        task: The task.

    Returns:
        float: Factor on each `log1p` of an inter-event time in minutes, fitted on the train
        split.
    """
    return task._metadata.time_scale


def read_test_split(task: Task) -> log_lib.Log:
    """Read a task's test split and its scored prefixes.

    Args:
        task: The task.

    Returns:
        log_lib.Log: The test split, whose `prefix_refs` are the prefixes a model is asked about
        and scored on.
    """
    return splits_lib.read(task._directory, splits_lib.Split.TEST)
