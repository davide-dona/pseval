import pathlib
import tempfile

import torch

from pseval.benchmark import benchmark as benchmark_lib
from pseval.benchmark import recipe as recipe_lib
from pseval.generation import generate
from pseval.metrics import scorer as scorer_lib
from pseval.preprocessing import pipeline, reference
from pseval.scoring import score


def build(
    recipe: recipe_lib.Recipe,
    log_path: str | pathlib.Path,
    directory: str | pathlib.Path,
    *,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> benchmark_lib.Benchmark:
    """Build a benchmark directory from an original log, its reference scores included.

    Args:
        recipe: The benchmark's name, how to read its log, and its protocol.
        log_path: The original log the benchmark is built from, a CSV file.
        directory: The benchmark directory to create, which `Benchmark.from_directory` opens.
        workers: Scoring processes for the reference, as `score` defaults them when None.
        device: The device the reference's signature kernels are solved on.

    Returns:
        benchmark_lib.Benchmark: The benchmark just built.

    Raises:
        FileExistsError: If `directory` exists.
        ValueError: If the log's digest is not the recipe's `source.log_digest`, or the log
            does not match the recipe's `source`.
    """
    log_path, directory = pathlib.Path(log_path), pathlib.Path(directory)
    device = torch.device(device)
    if recipe_lib.log_digest(log_path) != recipe.source.log_digest:
        raise ValueError(f'{log_path} is not the log the {recipe.name} recipe names')

    # Filter and split the log, then fit the scorer on train.
    protocol = recipe.protocol
    log = pipeline.read_original(source=recipe.source, path=log_path)
    max_length = pipeline.length_cutoff(protocol=protocol, log=log)
    split = pipeline.split_log(
        protocol=protocol,
        log=log,
        max_length=max_length,
        case_columns=recipe.source.case_columns,
    )
    scorer = scorer_lib.Scorer.fit(
        train=split.train,
        declare_hard_min_support=protocol.declare_hard_min_support,
        declare_hard_min_confidence=protocol.declare_hard_min_confidence,
        declare_max_cardinality=protocol.declare_max_cardinality,
    )
    benchmark = benchmark_lib.write(
        directory=directory,
        recipe=recipe,
        train=split.train,
        validation=split.validation,
        test=split.test,
        scorer=scorer,
    )

    # Score the unconditional reference, used for the `skill` metric; its generations are not
    # kept.
    with tempfile.TemporaryDirectory() as temporary:
        generations = generate.generate(
            model=reference.Unconditional(train=benchmark.train, seed=reference.SEED),
            benchmark=benchmark,
            path=pathlib.Path(temporary) / 'generations.parquet',
            model_name='unconditional',
        )
        score.score(
            generations=generations,
            benchmark=benchmark,
            path=benchmark_lib.reference_scores_path(benchmark),
            workers=workers,
            device=device,
        )
    return benchmark
