import pathlib

from pseval.benchmark import benchmark as benchmark_lib
from pseval.benchmark import recipe as recipe_lib
from pseval.preprocessing import pipeline


def build(
    recipe: recipe_lib.Recipe,
    log_path: str | pathlib.Path,
    directory: str | pathlib.Path,
) -> benchmark_lib.Benchmark:
    """Build a benchmark directory from an original log.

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
    log = pipeline.read_original(source=recipe.source, path=log_path)
    splits = pipeline.split_log(
        protocol=recipe.protocol,
        log=log,
        max_length=pipeline.length_cutoff(protocol=recipe.protocol, log=log),
        case_columns=recipe.source.case_columns,
    )
    return benchmark_lib.create(directory, recipe=recipe, splits=splits)
