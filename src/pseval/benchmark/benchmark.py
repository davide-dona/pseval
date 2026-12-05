import functools
import pathlib
from typing import Self

from pseval import provenance as provenance_lib
from pseval.benchmark import components, hub
from pseval.benchmark import recipe as recipe_lib
from pseval.benchmark import splits as splits_lib
from pseval.benchmark.components import declare as declare_lib
from pseval.benchmark.components import generation_limits as generation_limits_lib
from pseval.benchmark.components import time_scale as time_scale_lib
from pseval.benchmark.components import vocabulary as vocabulary_lib
from pseval.log import log as log_lib


def files() -> tuple[str, ...]:
    """The files of a benchmark directory, each named by the type that stores it. The benchmark
    digest covers exactly these."""
    return (*splits_lib.Split, recipe_lib.Recipe.FILE, *components.REGISTRY)


class Benchmark:
    """One benchmark: its splits, its recipe, and every component fitted on them."""

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory, as `create` lays it out.
        """
        self._directory = directory
        self._recipe = recipe_lib.Recipe.load(directory / recipe_lib.Recipe.FILE)
        self._components = {
            kind: kind.load(directory / kind.FILE) for kind in components.REGISTRY.values()
        }
        self._digest = provenance_lib.digest_files(directory / file for file in files())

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
    def vocabulary(self) -> vocabulary_lib.Vocabulary:
        """The train activities and `UNK`, which every other activity is scored as."""
        return self._component(vocabulary_lib.Vocabulary)

    @property
    def declare(self) -> declare_lib.DeclareModel:
        """The Declare model mined on train, whose rules full conformance checks."""
        return self._component(declare_lib.DeclareModel)

    @property
    def time_scale(self) -> time_scale_lib.TimeScale:
        """The time scale of the signature kernel's path embedding, fitted on train."""
        return self._component(time_scale_lib.TimeScale)

    @property
    def generation_limits(self) -> generation_limits_lib.GenerationLimits:
        """What a sampled suffix may hold, such as `max_suffix_length`."""
        return self._component(generation_limits_lib.GenerationLimits)

    def _component[C: components.Component](self, kind: type[C]) -> C:
        """The loaded component of type `kind`."""
        stored = self._components[kind]
        assert isinstance(stored, kind)
        return stored

    @functools.cached_property
    def train(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        return splits_lib.read(self._directory, splits_lib.Split.VALIDATION)


def create(
    directory: pathlib.Path,
    *,
    recipe: recipe_lib.Recipe,
    splits: splits_lib.Splits,
) -> Benchmark:
    """Fit every component on the splits and write a benchmark directory.

    Every component but the generation limits is fitted on train alone.

    Args:
        directory: The benchmark directory to create, which `Benchmark.from_directory` opens.
        recipe: The recipe the benchmark is built from.
        splits: The three splits.

    Returns:
        Benchmark: The benchmark just written.

    Raises:
        FileExistsError: If `directory` exists.
        ValueError: If the train split holds an activity named `UNK`.
    """
    fitted = [
        kind.fit(splits=splits, protocol=recipe.protocol) for kind in components.REGISTRY.values()
    ]
    directory.mkdir(parents=True)
    splits.save(directory)
    recipe.save(directory / recipe_lib.Recipe.FILE)
    for component in fitted:
        component.save(directory / component.FILE)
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
    return splits_lib.read(benchmark.directory, splits_lib.Split.TEST)
