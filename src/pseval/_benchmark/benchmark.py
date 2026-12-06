import functools
import pathlib
from typing import Self

from pseval import _provenance as provenance_lib
from pseval._benchmark import hub
from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.fitted import declare as declare_lib
from pseval._benchmark.fitted import metadata as metadata_lib
from pseval._benchmark.fitted import tokenizer as tokenizer_lib
from pseval._log import log as log_lib
from pseval._preprocessing import pipeline


def files() -> tuple[str, ...]:
    """The files of a benchmark directory, each named by the type that stores it. The benchmark
    digest covers exactly these."""
    return (
        *splits_lib.Split,
        recipe_lib.Recipe.FILE,
        metadata_lib.Metadata.FILE,
        declare_lib.DeclareModel.FILE,
    )


class Benchmark:
    """One benchmark: its splits, its recipe, and the state fitted on its train split."""

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory, as `build` lays it out.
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
        """Build a benchmark directory from an original log.

        Reads, filters, and splits the log, fits the metadata and the Declare model on the train
        split alone, and writes them all.

        Args:
            recipe: The benchmark's name, how to read its log, and its protocol.
            log_path: The original log the benchmark is built from, a CSV file.
            directory: The benchmark directory to create, which `from_directory` opens.

        Returns:
            Benchmark: The benchmark just built.

        Raises:
            FileExistsError: If `directory` exists.
            ValueError: If the log does not match the recipe's `source`, or the train split holds
                an activity named `UNK`.
        """
        log_path, directory = pathlib.Path(log_path), pathlib.Path(directory)
        log = pipeline.read_original(source=recipe.source, path=log_path)
        splits = pipeline.split_log(
            protocol=recipe.protocol,
            log=log,
            max_length=pipeline.length_cutoff(protocol=recipe.protocol, log=log),
            case_columns=recipe.source.case_columns,
        )
        metadata = metadata_lib.Metadata.fit(splits.train)
        declare_model = declare_lib.DeclareModel.fit(train=splits.train, protocol=recipe.protocol)
        directory.mkdir(parents=True)
        splits.save(directory)
        recipe.save(directory / recipe_lib.Recipe.FILE)
        metadata.save(directory / metadata_lib.Metadata.FILE)
        declare_model.save(directory / declare_lib.DeclareModel.FILE)
        return cls(directory)

    @classmethod
    def from_hub(cls, name: str) -> Self:
        """Load a benchmark published on the Hugging Face Hub. If already downloaded,
        read it from the local cache.

        Args:
            name: The benchmark's name, such as `'sepsis'`.

        Returns:
            Benchmark: The published benchmark.

        Raises:
            ValueError: If the Hub holds no benchmark named `name`.
        """
        return cls(hub.download_benchmark(name))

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
    def recipe(self) -> recipe_lib.Recipe:
        """The recipe the benchmark was built from: its name, how its log was read, and protocol."""
        return self._recipe

    @property
    def digest(self) -> provenance_lib.Digest:
        """The identity every generations and scores file of this benchmark names."""
        return self._digest

    @property
    def tokenizer(self) -> tokenizer_lib.Tokenizer:
        """Codes activity names by the train activities, every other one as `UNK`."""
        return self._metadata.tokenizer

    @property
    def max_suffix_length(self) -> int:
        """The most events a sample may hold: the longest suffix a train case has."""
        return self._metadata.max_suffix_length

    @functools.cached_property
    def train(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.VALIDATION)


# The free functions below read what `Benchmark` keeps out of the API a model author holds: the
# state only scoring reads, and the test split.


def declare_model(benchmark: Benchmark) -> declare_lib.DeclareModel:
    """The Declare model of a benchmark, which full conformance checks.

    Args:
        benchmark: The benchmark.

    Returns:
        declare_lib.DeclareModel: The model mined on the train split.
    """
    return benchmark._declare_model


def time_scale(benchmark: Benchmark) -> float:
    """The time scale of a benchmark's signature kernel path embedding.

    Args:
        benchmark: The benchmark.

    Returns:
        float: Factor on each `log1p` of an inter-event time in minutes, fitted on the train
        split.
    """
    return benchmark._metadata.time_scale


def read_test_split(benchmark: Benchmark) -> log_lib.Log:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        log_lib.Log: The test split, whose `prefix_refs` are the prefixes a model is asked about
        and scored on.
    """
    return splits_lib.read(benchmark._directory, splits_lib.Split.TEST)
