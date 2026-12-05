import functools
import pathlib
from typing import Self

from pseval import _provenance as provenance_lib
from pseval._benchmark import hub
from pseval._benchmark import recipe as recipe_lib
from pseval._benchmark import splits as splits_lib
from pseval._benchmark.components import base as components_base
from pseval._benchmark.components import generation_limits as generation_limits_lib
from pseval._benchmark.components import vocabulary as vocabulary_lib
from pseval._log import log as log_lib
from pseval._preprocessing import pipeline


def files() -> tuple[str, ...]:
    """The files of a benchmark directory, each named by the type that stores it. The benchmark
    digest covers exactly these."""
    return (*splits_lib.Split, recipe_lib.Recipe.FILE, *components_base.REGISTRY)


class Benchmark:
    """One benchmark: its splits, its recipe, and every component fitted on them."""

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory, as `build` lays it out.
        """
        self._directory = directory
        self._recipe = recipe_lib.Recipe.load(directory / recipe_lib.Recipe.FILE)
        self._components = {
            kind: kind.load(directory / kind.FILE) for kind in components_base.REGISTRY.values()
        }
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

        Reads, filters, and splits the log, fits every component on the splits, and writes them
        all. Every component but the generation limits is fitted on train alone.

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
        fitted = [
            kind.fit(splits=splits, protocol=recipe.protocol)
            for kind in components_base.REGISTRY.values()
        ]
        directory.mkdir(parents=True)
        splits.save(directory)
        recipe.save(directory / recipe_lib.Recipe.FILE)
        for component in fitted:
            component.save(directory / component.FILE)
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
            ValueError: If the Hub holds no benchmark named `name`, or the download holds
                another benchmark or files other than a benchmark's.
        """
        directory = hub.download_benchmark(name)
        found = {path.name for path in directory.iterdir()}
        layout = set(files())
        if found != layout:
            raise ValueError(
                f'The {name!r} download holds the files {sorted(found)}, not {sorted(layout)}'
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
    def recipe(self) -> recipe_lib.Recipe:
        """The recipe the benchmark was built from: its name, how its log was read, and protocol."""
        return self._recipe

    @property
    def digest(self) -> provenance_lib.Digest:
        """The identity every generations and scores file of this benchmark names."""
        return self._digest

    @property
    def vocabulary(self) -> vocabulary_lib.Vocabulary:
        """The train activities and `UNK`, which every other activity is scored as."""
        return component(benchmark=self, kind=vocabulary_lib.Vocabulary)

    @property
    def generation_limits(self) -> generation_limits_lib.GenerationLimits:
        """What a sampled suffix may hold, such as `max_suffix_length`."""
        return component(benchmark=self, kind=generation_limits_lib.GenerationLimits)

    @functools.cached_property
    def train(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.VALIDATION)


# The free functions below read what `Benchmark` keeps out of the API a model author holds: the
# components only scoring reads, and the test split.


def component[C: components_base.Component](benchmark: Benchmark, kind: type[C]) -> C:
    """The loaded component of type `kind` of a benchmark.

    Args:
        benchmark: The benchmark.
        kind: The component's type, such as `DeclareModel`.

    Returns:
        C: The component, as stored in the benchmark directory.
    """
    stored = benchmark._components[kind]
    assert isinstance(stored, kind)
    return stored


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
