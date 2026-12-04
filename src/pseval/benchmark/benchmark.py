import enum
import functools
import json
import pathlib
from typing import Self

import pandas as pd
import pyarrow.parquet as pq

from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval.benchmark import hub, splits
from pseval.benchmark import recipe as recipe_lib
from pseval.metrics import scorer as scorer_lib


class _File(enum.StrEnum):
    """The files of a benchmark directory, each valued by its name. The benchmark digest covers
    exactly these."""

    TRAIN = 'train.parquet'
    VALIDATION = 'validation.parquet'
    TEST = 'test.parquet'
    TASK = 'task.json'
    SCORER = 'scorer.json'
    DECLARE_HARD = 'declare_hard.json'
    DECLARE_SOFT = 'declare_soft.json'
    RECIPE = 'recipe.json'


# The key of the length cap in the task file, which `write` writes and `Benchmark` reads.
_MAX_SUFFIX_LENGTH_KEY = 'max_suffix_length'


class Benchmark:
    """One benchmark: a directory holding its splits, task, scorer, and recipe.

    Open a published benchmark with `from_hub` and a local one, built by
    `pseval.preprocessing.build`, with `from_directory`. `train` and `validation` are what a
    model may learn and select from, and `max_suffix_length` the most events its samples may
    hold. The test split is reached only through `read_test_split`, by `pseval.generate`, which
    hands a model nothing past a prefix's last event, and by scoring.
    """

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory, as `write` lays it out.

        Raises:
            ValueError: If the splits hold different provenances.
        """
        provenances = [
            provenance_lib.Provenance.read(pq.read_schema(directory / split))
            for split in (_File.TRAIN, _File.VALIDATION, _File.TEST)
        ]
        if any(provenance != provenances[0] for provenance in provenances):
            raise ValueError(f'The splits under {directory} hold different provenances')
        self._directory = directory
        self._recipe = recipe_lib.Recipe.load(directory / _File.RECIPE)
        self._digest = provenance_lib.digest_files(directory / file for file in _File)
        task = json.loads((directory / _File.TASK).read_bytes())
        self._max_suffix_length = int(task[_MAX_SUFFIX_LENGTH_KEY])
        self._scorer = scorer_lib.Scorer.load(
            path=directory / _File.SCORER,
            hard=directory / _File.DECLARE_HARD,
            soft=directory / _File.DECLARE_SOFT,
        )

    @classmethod
    def from_hub(cls, name: hub.Published | str) -> Self:
        """Open a published benchmark of this pseval release, downloading it from the Hugging
        Face Hub unless it is cached.

        Args:
            name: A member of `pseval.Published`, or its value such as `'sepsis'`.

        Returns:
            Benchmark: The published benchmark, as this release pins it.

        Raises:
            ValueError: If `name` is not published, or the download holds another benchmark or
                files other than the pinned ones.
            RuntimeError: If this pseval pins no published benchmarks.
        """
        try:
            published = hub.Published(name)
        except ValueError:
            names = [str(member) for member in hub.Published]
            raise ValueError(f'{name!r} is not a published benchmark, one of {names}') from None
        expected = hub.expected_digest(published)
        benchmark = cls(hub.download(published))
        if benchmark.recipe.name != published:
            raise ValueError(
                f'The {str(published)!r} download holds the {benchmark.recipe.name!r} benchmark'
            )
        if benchmark.digest != expected:
            raise ValueError(
                f'The {str(published)!r} download has digest {benchmark.digest[:12]}, '
                f'not the pinned {expected[:12]}'
            )
        return benchmark

    @classmethod
    def from_directory(cls, directory: str | pathlib.Path) -> Self:
        """Open a local benchmark directory, as `pseval.preprocessing.build` writes it.

        Args:
            directory: The benchmark directory.

        Returns:
            Benchmark: The benchmark the directory holds.

        Raises:
            ValueError: If the splits hold different provenances.
        """
        return cls(pathlib.Path(directory))

    @property
    def directory(self) -> pathlib.Path:
        return self._directory

    @property
    def recipe(self) -> recipe_lib.Recipe:
        """The recipe the benchmark was built from: its name, original log, and protocol."""
        return self._recipe

    @property
    def digest(self) -> provenance_lib.Digest:
        """The identity every generations and scores file of this benchmark names."""
        return self._digest

    @property
    def max_suffix_length(self) -> int:
        """The most events a sample may hold, the longest suffix a kept case can have."""
        return self._max_suffix_length

    @property
    def scorer(self) -> scorer_lib.Scorer:
        """The scorer fitted on train."""
        return self._scorer

    @functools.cached_property
    def train(self) -> log_lib.Log:
        return splits.read_split(self._directory / _File.TRAIN)

    @functools.cached_property
    def validation(self) -> log_lib.Log:
        return splits.read_split(self._directory / _File.VALIDATION)


def write(
    directory: pathlib.Path,
    *,
    recipe: recipe_lib.Recipe,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    max_suffix_length: int,
    scorer: scorer_lib.Scorer,
) -> Benchmark:
    """Write a benchmark directory, without its reference scores.

    Args:
        directory: The benchmark directory to create, which `Benchmark.from_directory` opens.
        recipe: The recipe the benchmark is built from.
        train: The train split's events, each case's rows consecutive and in time order, with the
            `log_lib.SHORTEST_PREFIX_LENGTH` column.
        validation: The validation split's events, in the same form.
        test: The test split's events, in the same form.
        max_suffix_length: The most events a sample may hold.
        scorer: The scorer fitted on train.

    Returns:
        Benchmark: The benchmark just written.

    Raises:
        FileExistsError: If `directory` exists.
    """
    directory.mkdir(parents=True)
    provenance = provenance_lib.Provenance(log=recipe.source.log_digest)
    for file, events in (
        (_File.TRAIN, train),
        (_File.VALIDATION, validation),
        (_File.TEST, test),
    ):
        splits.write_split(events=events, path=directory / file, provenance=provenance)
    task = {_MAX_SUFFIX_LENGTH_KEY: max_suffix_length}
    (directory / _File.TASK).write_text(json.dumps(task, indent=4) + '\n')
    scorer.save(
        path=directory / _File.SCORER,
        hard=directory / _File.DECLARE_HARD,
        soft=directory / _File.DECLARE_SOFT,
    )
    recipe.save(directory / _File.RECIPE)
    return Benchmark(directory)


def read_test_split(benchmark: Benchmark) -> log_lib.Log:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        log_lib.Log: The test split, whose `prefix_refs` are the prefixes a model is asked about
        and scored on.
    """
    return splits.read_split(benchmark.directory / _File.TEST)


def reference_scores_path(benchmark: Benchmark) -> pathlib.Path:
    """The scores file of a benchmark's unconditional reference, written by `build`, read by
    `skill`.

    The reference scores sit outside the digest, since they are scored on the benchmark and name
    its digest in their provenance.

    Args:
        benchmark: The benchmark.

    Returns:
        pathlib.Path: The reference scores file inside the benchmark directory.
    """
    return benchmark.directory / 'reference_scores.parquet'
