import pathlib

from pseval.benchmark import benchmark as benchmark_lib
from pseval.benchmark import recipe as recipe_lib
from pseval.metrics import scorer as scorer_lib
from pseval.preprocessing import pipeline


def build(
    recipe: recipe_lib.Recipe,
    log_path: str | pathlib.Path,
    directory: str | pathlib.Path,
) -> benchmark_lib.Benchmark:
    """Build a benchmark directory from an original log.

    Its reference scores, which `pseval.skill` compares with, are scored apart by
    `pseval.score_reference`.

    Args:
        recipe: The benchmark's name, how to read its log, and its protocol.
        log_path: The original log the benchmark is built from, a CSV file.
        directory: The benchmark directory to create, which `Benchmark.from_directory` opens.

    Returns:
        benchmark_lib.Benchmark: The benchmark just built.

    Raises:
        FileExistsError: If `directory` exists.
        ValueError: If the log does not match the recipe's `source`.
    """
    log_path, directory = pathlib.Path(log_path), pathlib.Path(directory)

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
    return benchmark_lib.write(
        directory=directory,
        recipe=recipe,
        train=split.train,
        validation=split.validation,
        test=split.test,
        scorer=scorer,
    )
