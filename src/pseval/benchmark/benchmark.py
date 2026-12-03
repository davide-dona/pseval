import functools
import json
import pathlib
from importlib import metadata

import pandas as pd
import pyarrow.parquet as pq

from pseval import data
from pseval import record as record_lib
from pseval.benchmark import spec as spec_lib
from pseval.benchmark import splits
from pseval.metrics import scorer as scorer_lib

# The files of a benchmark directory, by role. The benchmark digest covers exactly these.
_FILES = {
    'train': 'train.parquet',
    'validation': 'validation.parquet',
    'test': 'test.parquet',
    'task': 'task.json',
    'scorer': 'scorer.json',
    'declare_hard': 'declare_hard.json',
    'declare_soft': 'declare_soft.json',
    'spec': 'spec.json',
}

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
            ValueError: If the splits hold different records.
        """
        paths = {role: directory / name for role, name in _FILES.items()}
        records = [
            record_lib.Record.from_schema(pq.read_schema(paths[split]))
            for split in ('train', 'validation', 'test')
        ]
        if any(record != records[0] for record in records):
            raise ValueError(f'The splits under {directory} hold different records')
        self._directory = directory
        self._dataset = records[0].dataset
        self._digest = record_lib.digest_files(paths.values())
        task = json.loads(paths['task'].read_bytes())
        self._max_suffix_length = int(task[_MAX_SUFFIX_LENGTH_KEY])
        self._scorer = scorer_lib.Scorer.load(
            path=paths['scorer'],
            hard=paths['declare_hard'],
            soft=paths['declare_soft'],
        )

    @property
    def directory(self) -> pathlib.Path:
        return self._directory

    @property
    def dataset(self) -> str:
        return self._dataset

    @property
    def digest(self) -> str:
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
    def train(self) -> data.Log:
        return splits.read_split(self._directory / _FILES['train'])

    @functools.cached_property
    def validation(self) -> data.Log:
        return splits.read_split(self._directory / _FILES['validation'])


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
        spec: The spec the benchmark is built from, naming its dataset and original log.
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
    paths = {role: directory / name for role, name in _FILES.items()}
    record = record_lib.Record(
        dataset=spec.name,
        model_name=None,
        inputs={record_lib.InputRole.ORIGINAL: spec.original_sha256},
    )
    splits.write_split(events=train, path=paths['train'], record=record)
    splits.write_split(events=validation, path=paths['validation'], record=record)
    splits.write_split(
        events=test,
        path=paths['test'],
        record=record,
        shortest_prefix_lengths=shortest_prefix_lengths,
    )
    task = {_MAX_SUFFIX_LENGTH_KEY: max_suffix_length}
    paths['task'].write_text(json.dumps(task, indent=4) + '\n')
    scorer.save(path=paths['scorer'], hard=paths['declare_hard'], soft=paths['declare_soft'])
    spec.save(paths['spec'])
    return Benchmark(directory)


def read_test_set(benchmark: Benchmark) -> splits.TestSet:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        splits.TestSet: The test split and the shortest scored prefix length of each case.
    """
    return splits.TestSet.read(benchmark.directory / _FILES['test'])


def reference_scores_path(benchmark: Benchmark) -> pathlib.Path:
    """The scores file of a benchmark's unconditional reference, written by `build`, read by
    `skill`.

    The reference scores sit outside the digest, since they are scored on the benchmark and name
    its digest in their record.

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
