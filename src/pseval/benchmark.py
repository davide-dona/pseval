import dataclasses
import functools
import hashlib
import json
import pathlib
from importlib import metadata

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval import contract as contract_lib
from pseval import data
from pseval import record as record_lib
from pseval.metrics import scorer as scorer_lib

# The Hugging Face dataset repository holding the published benchmarks, one directory per dataset
# and one tag per pseval release.
HUB_REPOSITORY = '446f6e6e79/pseval'

# The files of a benchmark directory, by name. The benchmark digest covers exactly these.
FILES = {
    'train': 'train.parquet',
    'validation': 'validation.parquet',
    'test': 'test.parquet',
    'contract': 'contract.json',
    'scorer': 'scorer.json',
    'declare_hard': 'declare_hard.json',
    'declare_soft': 'declare_soft.json',
    'spec': 'spec.json',
}

# The splits, each holding the benchmark's record in its Parquet metadata.
SPLITS = ('train', 'validation', 'test')

# The scores of the unconditional reference. Outside the digest, since they are scored on the
# benchmark and name its digest in their record.
REFERENCE_SCORES = 'reference_scores.parquet'

# The length of each case's shortest scored prefix, a column of the test split only. It is 1
# except on the test cases running across the split separation, whose prefixes ending before it
# would be predicted with training data from their future.
SHORTEST_PREFIX_LENGTH_KEY = '_shortest_prefix_length'


class Benchmark:
    """One dataset's benchmark: a directory holding `FILES` and the reference scores.

    `train` and `validation` are what a model may learn and select from, and `contract` what its
    forecasts must honor. The test split is reached only through `read_test_set`, by
    `pseval.generate`, which hands a model nothing past a prefix's last event, and by scoring.
    """

    def __init__(self, directory: pathlib.Path) -> None:
        """
        Args:
            directory: The benchmark directory.

        Raises:
            ValueError: If the splits hold different records.
        """
        records = [
            record_lib.Record.from_schema(pq.read_schema(directory / FILES[s])) for s in SPLITS
        ]
        if any(record != records[0] for record in records):
            raise ValueError(f'The splits under {directory} hold different records')
        self._directory = directory
        self._dataset = records[0].dataset
        self._digest = _directory_digest(directory)
        self._contract = contract_lib.Contract.load(directory / FILES['contract'])
        self._scorer = scorer_lib.Scorer.load(
            contract=self._contract,
            path=directory / FILES['scorer'],
            hard=directory / FILES['declare_hard'],
            soft=directory / FILES['declare_soft'],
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
    def contract(self) -> contract_lib.Contract:
        """What every forecast must honor: the vocabulary and the length cap of its samples."""
        return self._contract

    @property
    def scorer(self) -> scorer_lib.Scorer:
        """The scorer fitted on train."""
        return self._scorer

    @functools.cached_property
    def train(self) -> data.Log:
        return read_split(self._directory / FILES['train'])

    @functools.cached_property
    def validation(self) -> data.Log:
        return read_split(self._directory / FILES['validation'])


@dataclasses.dataclass(frozen=True, eq=False)
class TestSet:
    """The test split and the prefixes scored on it.

    Attributes:
        log: The test split.
        shortest_prefix_lengths: `[cases]` the length of each case's shortest scored prefix, in
            case order.
    """

    log: data.Log
    shortest_prefix_lengths: np.ndarray

    def prefixes(self) -> list[data.Prefix]:
        """Every scored test prefix, in log order, each case's from its shortest scored one.

        Returns:
            list[data.Prefix]: The prefixes a model is asked about and scored on.
        """
        return self.log.prefixes(shortest_lengths=self.shortest_prefix_lengths)


def read_test_set(benchmark: Benchmark) -> TestSet:
    """Read a benchmark's test split and its scored prefixes.

    Only `pseval.generate` and scoring call this: a model never sees the test split.

    Args:
        benchmark: The benchmark.

    Returns:
        TestSet: The test split and the shortest scored prefix length of each case.
    """
    events = pd.read_parquet(benchmark.directory / FILES['test'])
    first_rows = events[data.CASE_KEY].ne(events[data.CASE_KEY].shift()).to_numpy()
    shortest_lengths = events.loc[first_rows, SHORTEST_PREFIX_LENGTH_KEY].to_numpy(np.int64)
    return TestSet(
        log=data.Log(events.drop(columns=SHORTEST_PREFIX_LENGTH_KEY)),
        shortest_prefix_lengths=shortest_lengths,
    )


def reference_scores_path(benchmark: Benchmark) -> pathlib.Path:
    """The scores file of a benchmark's unconditional reference, read only by `skill`."""
    return benchmark.directory / REFERENCE_SCORES


def _directory_digest(directory: pathlib.Path) -> str:
    """Return the digest of a benchmark directory: the SHA-256 of the digests of its `FILES`."""
    digests = {name: record_lib.digest(directory / file) for name, file in FILES.items()}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def load_benchmark(dataset: str, *, root: str | pathlib.Path | None = None) -> Benchmark:
    """Load a benchmark.

    Args:
        dataset: One of `sepsis`, `bpic12`, `bpic17`, `bpic19`.
        root: A local root holding `<dataset>/`, instead of downloading the benchmark of this
            pseval release from the Hugging Face Hub into its cache.

    Raises:
        ValueError: If the root holds no benchmark of that dataset under its name.
    """
    if root is None:
        import huggingface_hub

        root = huggingface_hub.snapshot_download(
            repo_id=HUB_REPOSITORY,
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


def write_split(
    events: pd.DataFrame,
    path: pathlib.Path,
    record: record_lib.Record,
    *,
    shortest_prefix_lengths: pd.Series | None = None,
) -> None:
    """Write one split of a benchmark.

    Args:
        events: The split's events, each case's rows consecutive and in time order.
        path: Destination file.
        record: The benchmark's record, stored in the split's metadata.
        shortest_prefix_lengths: The shortest scored prefix length of every case, indexed by case,
            stored for the test split.
    """
    if shortest_prefix_lengths is not None:
        events = events.assign(
            **{SHORTEST_PREFIX_LENGTH_KEY: events[data.CASE_KEY].map(shortest_prefix_lengths)}
        )
    table = pa.Table.from_pandas(events, preserve_index=False)
    pq.write_table(table.cast(record.attach_to(table.schema)), path)


def read_split(path: pathlib.Path) -> data.Log:
    """Read one split written by `write_split`, without the shortest scored prefix lengths.

    Args:
        path: The split file.

    Returns:
        data.Log: The split's events.
    """
    events = pd.read_parquet(path)
    return data.Log(events.drop(columns=SHORTEST_PREFIX_LENGTH_KEY, errors='ignore'))
