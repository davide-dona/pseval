import numpy as np
import pandas as pd

from pseval import benchmark as benchmark_lib
from pseval import model as model_lib
from pseval.metrics import columns as metric_columns
from pseval.scoring import summary as summary_lib


def validate(
    model: model_lib.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    *,
    max_prefixes: int | None = None,
    num_samples: int = 32,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, dict[str, float]]:
    """Score a model on validation prefixes.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        benchmark: The benchmark whose validation split to read.
        max_prefixes: How many validation prefixes to score, drawn uniformly from `seed`, so
            every call with the same seed scores the same ones. Every prefix when None or when the
            split holds no more.
        num_samples: Draws per prefix, at least two.
        seed: Seed of the prefix subset and of the draws.
        batch_size: Prefixes per `sample` call.

    Returns:
        Every metric's equal-weight mean over the scored prefixes, grouped by family, with
        families and metrics in `METRIC_FAMILIES` order. Which one selects the model is its
        author's choice.

    Raises:
        ValueError: If `max_prefixes` is below one, or if the draws break the protocol contract,
            which also asks for at least two draws per prefix.
    """
    if max_prefixes is not None and max_prefixes < 1:
        raise ValueError('max_prefixes must be at least one')
    # Prepare the validation data, sorted by prefix length as generation does
    log = benchmark.validation
    prefixes = log.prefixes()
    if max_prefixes is not None and max_prefixes < len(prefixes):
        drawn = np.random.default_rng(seed).choice(len(prefixes), size=max_prefixes, replace=False)
        prefixes = [prefixes[index] for index in drawn]
    prefixes = sorted(prefixes, key=lambda prefix: prefix.length)

    scorer = benchmark.scorer
    scores = []
    # Score the prefixes in batches, to avoid memory blowup on large logs
    for batch, start in enumerate(range(0, len(prefixes), batch_size)):
        batch_prefixes = prefixes[start : start + batch_size]
        # Draw the suffixes from the model, then score them
        forecasts = model_lib.forecast(
            model, log.batch(batch_prefixes), num_samples, seed=model_lib.batch_seed(seed, batch)
        )
        scores.append(
            scorer.score(
                log, list(zip(batch_prefixes, forecasts, strict=True)), num_samples=num_samples
            )
        )
    overall = summary_lib.means(pd.concat(scores, ignore_index=True))
    return {
        family: {key: overall[key] for key in keys}
        for family, keys in metric_columns.METRIC_FAMILIES.items()
    }
