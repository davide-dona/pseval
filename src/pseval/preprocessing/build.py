import pathlib
import tempfile

from pseval import benchmark as benchmark_lib
from pseval import contract as contract_lib
from pseval import data
from pseval import record as record_lib
from pseval.generation import generate
from pseval.metrics import scorer as scorer_lib
from pseval.preprocessing import pipeline, specs
from pseval.scoring import reference, score


def build(
    spec: specs.DatasetSpec,
    original: pathlib.Path,
    root: pathlib.Path,
    *,
    workers: int | None = None,
) -> benchmark_lib.Benchmark:
    """Build a benchmark under a local root, its reference scores included.

    Args:
        spec: The dataset's spec.
        original: The original log.
        root: The local root; the benchmark is written to `root/<dataset>/`, the layout
            `load_benchmark(dataset, root=root)` reads.
        workers: Scoring processes for the reference, as `score` defaults them when None.

    Raises:
        FileExistsError: If `root/<dataset>/` exists.
        ValueError: If the original log is not the one `spec` names.
    """
    # Create the directory and write the splits, scorer, and spec.
    directory = root / spec.name
    _write_files(spec, original, directory)
    benchmark = benchmark_lib.Benchmark(directory)

    # Build the unconditional reference scores, used for the `skill` metric.
    # Once scored, the generation file is deleted.
    with tempfile.TemporaryDirectory() as temporary:
        generations = generate.generate(
            model=reference.Unconditional(benchmark.train),
            benchmark=benchmark,
            path=pathlib.Path(temporary) / 'generations.parquet',
            model_name='unconditional',
        )
        score.score(
            generations, benchmark, path=directory / benchmark_lib.REFERENCE_SCORES, workers=workers
        )
    return benchmark


def _write_files(spec: specs.DatasetSpec, original: pathlib.Path, directory: pathlib.Path) -> None:
    """Write the splits, the contract and scorer fitted on train, and the spec: every `FILES`."""
    # Check the originality of the log
    if record_lib.digest(original) != spec.original_sha256:
        raise ValueError(f'{original} is not the original {spec.name} log')

    # Build the record of the log
    directory.mkdir(parents=True)
    record = record_lib.Record(
        dataset=spec.name,
        model_name=None,
        inputs={record_lib.InputRole.ORIGINAL: spec.original_sha256},
    )

    # Split the log and write the splits
    log = pipeline.read_original(spec=spec, path=original)
    max_length = pipeline.length_cutoff(spec=spec, log=log)
    split = pipeline.split_log(spec=spec, log=log, max_length=max_length)
    benchmark_lib.write_split(split.train, directory / benchmark_lib.FILES['train'], record)
    benchmark_lib.write_split(
        split.validation, directory / benchmark_lib.FILES['validation'], record
    )
    benchmark_lib.write_split(
        split.test,
        directory / benchmark_lib.FILES['test'],
        record,
        shortest_prefix_lengths=split.shortest_prefix_lengths,
    )
    train = data.Log(split.train)
    contract = contract_lib.Contract.fit(train=train, max_suffix_length=max_length)
    contract.save(directory / benchmark_lib.FILES['contract'])
    scorer = scorer_lib.Scorer.fit(
        train=train,
        contract=contract,
        declare_hard_min_support=spec.declare_hard_min_support,
        declare_hard_min_confidence=spec.declare_hard_min_confidence,
        declare_max_cardinality=spec.declare_max_cardinality,
    )
    scorer.save(
        path=directory / benchmark_lib.FILES['scorer'],
        hard=directory / benchmark_lib.FILES['declare_hard'],
        soft=directory / benchmark_lib.FILES['declare_soft'],
    )
    spec.save(directory / benchmark_lib.FILES['spec'])
