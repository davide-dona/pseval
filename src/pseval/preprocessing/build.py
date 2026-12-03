import pathlib
import tempfile

from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval.benchmark import benchmark as benchmark_lib
from pseval.benchmark import spec as spec_lib
from pseval.generation import generate
from pseval.metrics import scorer as scorer_lib
from pseval.preprocessing import pipeline
from pseval.scoring import reference, score


def build(
    spec: spec_lib.DatasetSpec,
    log_path: str | pathlib.Path,
    root: str | pathlib.Path,
    *,
    workers: int | None = None,
) -> benchmark_lib.Benchmark:
    """Build a benchmark under a local root, its reference scores included.

    Args:
        spec: The dataset's spec.
        log_path: The log the benchmark is built from, a CSV file.
        root: The local root; the benchmark is written to `root/<dataset>/`, the layout
            `load_benchmark(dataset, root=root)` reads.
        workers: Scoring processes for the reference, as `score` defaults them when None.

    Returns:
        benchmark_lib.Benchmark: The benchmark just built.

    Raises:
        FileExistsError: If `root/<dataset>/` exists.
        ValueError: If the log is not the one `spec` names.
    """
    log_path, root = pathlib.Path(log_path), pathlib.Path(root)
    if provenance_lib.digest(log_path) != spec.log_digest:
        raise ValueError(f'{log_path} is not the {spec.name} log')

    # Filter and split the log, then fit the scorer on train.
    log = pipeline.read_original(spec=spec, path=log_path)
    max_length = pipeline.length_cutoff(spec=spec, log=log)
    split = pipeline.split_log(spec=spec, log=log, max_length=max_length)
    train = log_lib.Log(split.train)
    scorer = scorer_lib.Scorer.fit(
        train=train,
        declare_hard_min_support=spec.declare_hard_min_support,
        declare_hard_min_confidence=spec.declare_hard_min_confidence,
        declare_max_cardinality=spec.declare_max_cardinality,
    )
    benchmark = benchmark_lib.write(
        root=root,
        spec=spec,
        train=split.train,
        validation=split.validation,
        test=split.test,
        shortest_prefix_lengths=split.shortest_prefix_lengths,
        # A prefix holds at least one event, so a suffix holds at most one less than its case.
        max_suffix_length=max_length - 1,
        scorer=scorer,
    )

    # Score the unconditional reference, used for the `skill` metric; its generations are not
    # kept.
    with tempfile.TemporaryDirectory() as temporary:
        generations = generate.generate(
            model=reference.Unconditional(benchmark.train, seed=reference.SEED),
            benchmark=benchmark,
            path=pathlib.Path(temporary) / 'generations.parquet',
            model_name='unconditional',
        )
        score.score(
            generations=generations,
            benchmark=benchmark,
            path=benchmark_lib.reference_scores_path(benchmark),
            workers=workers,
        )
    return benchmark
