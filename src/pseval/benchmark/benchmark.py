import enum
import functools
import json
import pathlib
from importlib import metadata

import pandas as pd
import pyarrow.parquet as pq

from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval.benchmark import spec as spec_lib
from pseval.benchmark import splits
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
    SPEC = 'spec.json'


# The key of the length cap in the task file, which `write` writes and `Benchmark` reads.
_MAX_SUFFIX_LENGTH_KEY = 'max_suffix_length'


class Benchmark:
    """One dataset's benchmark: a directory holding its splits, task, scorer, and spec.

    `train` and `validation` are what a model may learn and select from, and `max_suffix_length`
    the most events its samples may hold. The test split is reached only through `read_test_set`, by
    `pseval.generate`, which hands a model nothing past a prefix's last event, and by scoring.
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
        self._dataset = spec_lib.DatasetSpec.load(directory / _File.SPEC).name
        self._digest = provenance_lib.digest_files(directory / file for file in _File)
        task = json.loads((directory / _File.TASK).read_bytes())
        self._max_suffix_length = int(task[_MAX_SUFFIX_LENGTH_KEY])
        self._scorer = scorer_lib.Scorer.load(
            path=directory / _File.SCORER,
            hard=directory / _File.DECLARE_HARD,
            soft=directory / _File.DECLARE_SOFT,
        )

    @property
    def directory(self) -> pathlib.Path:
        return self._directory

    @property
    def dataset(self) -> spec_lib.DatasetName:
        return self._dataset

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
    root: pathlib.Path,
    *,
    spec: spec_lib.DatasetSpec,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    shortest_prefix_lengths: pd.Series,
    max_suffix_length: int,
    scorer: scorer_lib.Scorer,
) -> Benchmark:
    """Write a benchmark under a local root, without its reference scores.

    Args:
        root: The local root; the benchmark is written to `root/<spec.name>/`, the layout
            `load_benchmark(spec.name, root=root)` reads.
        spec: The spec the benchmark is built from, naming its dataset and log.
        train: The train split's events, each case's rows consecutive and in time order.
        validation: The validation split's events, in the same order.
        test: The test split's events, in the same order.
        shortest_prefix_lengths: The shortest scored prefix length of every test case, indexed
            by case.
        max_suffix_length: The most events a sample may hold.
        scorer: The scorer fitted on train.

    Returns:
        Benchmark: The benchmark just written.

    Raises:
        FileExistsError: If `root/<spec.name>/` exists.
    """
    directory = root / spec.name
    directory.mkdir(parents=True)
    provenance = provenance_lib.Provenance(log=spec.log_digest)
    splits.write_split(events=train, path=directory / _File.TRAIN, provenance=provenance)
    splits.write_split(events=validation, path=directory / _File.VALIDATION, provenance=provenance)
    splits.write_split(
        events=test,
        path=directory / _File.TEST,
        provenance=provenance,
        shortest_prefix_lengths=shortest_prefix_lengths,
    )
    task = {_MAX_SUFFIX_LENGTH_KEY: max_suffix_length}
    (directory / _File.TASK).write_text(json.dumps(task, indent=4) + '\n')
    scorer.save(
        path=directory / _File.SCORER,
        hard=directory / _File.DECLARE_HARD,
        soft=directory / _File.DECLARE_SOFT,
    )
    spec.save(directory / _File.SPEC)
    return Benchmark(directory)


def read_test_set(benchmark: Benchmark) -> splits.TestSet:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        splits.TestSet: The test split and the shortest scored prefix length of each case.
    """
    return splits.TestSet.read(benchmark.directory / _File.TEST)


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


def load_benchmark(dataset: str, *, root: str | pathlib.Path | None = None) -> Benchmark:
    """Load a benchmark.

    The published benchmarks live in a Hugging Face dataset repository, one directory per dataset
    and one tag per pseval release.

    Args:
        dataset: One of `sepsis`, `bpic12`, `bpic17`, `bpic19`.
        root: A local root holding `<dataset>/`, instead of downloading the benchmark of this
            pseval release from the Hugging Face Hub into its cache.

    Returns:
        Benchmark: The benchmark of `dataset`.

    Raises:
        ValueError: If the root holds no benchmark of that dataset under its name.
    """
    if root is None:
        import huggingface_hub

        root = huggingface_hub.snapshot_download(
            repo_id='446f6e6e79/pseval',
            repo_type='dataset',
            revision=f'v{metadata.version("pseval")}',
            allow_patterns=f'{dataset}/**',
        )
    root = pathlib.Path(root)
    if not (root / dataset).is_dir():
        raise ValueError(f'No {dataset!r} benchmark under {root}')
    benchmark = Benchmark(root / dataset)
    if benchmark.dataset != dataset:
        raise ValueError(f'{root / dataset} holds the {benchmark.dataset!r} benchmark')
    return benchmark
