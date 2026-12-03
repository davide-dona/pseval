import math
import pathlib

import tqdm

from pseval import model as model_lib
from pseval import record as record_lib
from pseval.benchmark import benchmark as benchmark_lib
from pseval.generation import store as generation_store


def generate(
    model: model_lib.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    path: pathlib.Path,
    *,
    model_name: str,
    num_samples: int = 100,
    seed: int = 42,
    batch_size: int = 256,
) -> pathlib.Path:
    """Sample suffixes for every test prefix and write the generations file.

    Args:
        model: The trained model.
        benchmark: The benchmark to generate on.
        path: Destination file. An existing file is replaced only once generation succeeds.
        model_name: The model's name, stored in the record of the generations and their scores.
        num_samples: Samples per prefix, at least two.
        seed: Seed every batch seed is derived from.
        batch_size: Prefixes per `sample` call.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If `num_samples` is below two, or if a forecast fails the checks of
            `pseval.model.forecast_batches`, such as the benchmark's length cap. Any earlier file
            at `path` is left as it was.
    """
    test = benchmark_lib.read_test_set(benchmark)
    prefixes = test.prefixes()
    record = record_lib.Record(
        dataset=benchmark.dataset,
        model_name=model_name,
        inputs={record_lib.InputRole.BENCHMARK: benchmark.digest},
    )
    batches = model_lib.forecast_batches(
        model=model,
        log=test.log,
        prefixes=prefixes,
        num_samples=num_samples,
        max_suffix_length=benchmark.max_suffix_length,
        seed=seed,
        batch_size=batch_size,
    )
    with generation_store.GenerationsWriter(path=path, record=record) as writer:
        for batch in tqdm.tqdm(
            batches,
            total=math.ceil(len(prefixes) / batch_size),
            desc='Generating',
            unit='batch',
        ):
            writer.write(batch)
    return path
