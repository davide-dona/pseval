import numpy as np
import pandas as pd

from pseval import model as model_lib
from pseval.benchmark import benchmark as benchmark_lib
from pseval.metrics import catalog
from pseval.scoring import summary as summary_lib


def validate(
    model: model_lib.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    *,
    max_prefixes: int | None = None,
    num_samples: int = 32,
    seed: int = 42,
    batch_size: int = 256,
) -> summary_lib.Summary:
    """Score a model on validation prefixes.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        benchmark: The benchmark whose validation split to read.
        max_prefixes: How many validation prefixes to score, drawn uniformly from `seed`, so
            every call with the same seed scores the same ones. Every prefix when None or when the
            split holds no more.
        num_samples: Samples per prefix, at least two.
        seed: Seed of the prefix subset and of the samples.
        batch_size: Prefixes per `sample` call.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the scored prefixes, overall
        and by length. Which one selects the model is its author's choice.

    Raises:
        ValueError: If `max_prefixes` or `num_samples` is too small, or if a forecast fails the
            checks of `pseval.model.forecast_batches`, such as the benchmark's length cap.
    """
    if max_prefixes is not None and max_prefixes < 1:
        raise ValueError('max_prefixes must be at least one')
    log = benchmark.validation
    prefixes = log.prefixes()
    if max_prefixes is not None and max_prefixes < len(prefixes):
        chosen = np.random.default_rng(seed).choice(len(prefixes), size=max_prefixes, replace=False)
        prefixes = [prefixes[index] for index in chosen]

    # Score batch by batch, so only one batch of samples is held in memory
    scored_batches = []
    for batch in model_lib.forecast_batches(
        model=model,
        log=log,
        prefixes=prefixes,
        num_samples=num_samples,
        max_suffix_length=benchmark.max_suffix_length,
        seed=seed,
        batch_size=batch_size,
    ):
        scored = [forecast.prefix for forecast in batch]
        keys = pd.DataFrame(
            {
                'prefix_length': [prefix.length for prefix in scored],
                'suffix_length': [len(log.suffix(prefix)) for prefix in scored],
            }
        )
        metrics = benchmark.scorer.score(log=log, forecasts=batch)
        scored_batches.append(pd.concat([keys, metrics], axis=1))
    return summary_lib.summarize(
        frame=pd.concat(scored_batches, ignore_index=True), names=list(catalog.METRIC_NAMES)
    )
