import pathlib

import tqdm

from pseval import benchmark as benchmark_lib
from pseval import model as model_lib
from pseval import record as record_lib
from pseval.generation import store as generation_store


def generate(
    model: model_lib.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    path: pathlib.Path,
    *,
    label: str,
    num_samples: int = 100,
    seed: int = 42,
    batch_size: int = 256,
) -> pathlib.Path:
    """Draw suffixes for every test prefix and write the generations file.

    Args:
        model: The trained model.
        benchmark: The benchmark to generate on.
        path: Destination file. An existing file is replaced only once generation succeeds.
        label: The model's name, stored in the record of the generations and their scores.
        num_samples: Draws per prefix, at least two.
        seed: Seed every batch seed is derived from.
        batch_size: Prefixes per `sample` call.

    Returns:
        `path`.

    Raises:
        ValueError: If the draws break the protocol contract, which also asks for at least two
            draws per prefix. Any earlier file at `path` is left as it was.
    """
    # Retrieve the test set and sort by prefix length
    test = benchmark._test()
    prefixes = sorted(test.prefixes(), key=lambda prefix: prefix.length)
    # Build the record of the generation file
    record = record_lib.Record(
        dataset=benchmark.dataset, label=label, inputs={'benchmark': benchmark.digest}
    )
    scorer = benchmark.scorer

    # Batched writing of the generations
    with generation_store.GenerationsWriter(path, record) as writer:
        starts = range(0, len(prefixes), batch_size)
        for batch, start in enumerate(tqdm.tqdm(starts, desc='Generating', unit='batch')):
            batch_prefixes = prefixes[start : start + batch_size]
            forecasts = model_lib.forecast(
                model,
                test.batch(batch_prefixes),
                num_samples,
                seed=model_lib.batch_seed(seed, batch),
            )
            for prefix, prefix_forecast in zip(batch_prefixes, forecasts, strict=True):
                scorer.require_forecast(prefix, prefix_forecast, num_samples=num_samples)
            writer.write(list(zip(batch_prefixes, forecasts, strict=True)))
    return path
