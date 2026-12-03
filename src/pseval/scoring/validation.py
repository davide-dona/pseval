import pandas as pd

from pseval.benchmark import benchmark as benchmark_lib
from pseval.metrics import catalog
from pseval.model import protocol, sampling
from pseval.scoring import summary as summary_lib


def validate(
    model: protocol.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    *,
    num_samples: int = 32,
    batch_size: int = 256,
) -> summary_lib.Summary:
    """Score a model on every validation prefix.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        benchmark: The benchmark whose validation split to read.
        num_samples: Samples per prefix, at least two.
        batch_size: Prefixes per `sample` call.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the validation prefixes, overall
        and by length. Which one selects the model is its author's choice.

    Raises:
        ValueError: If `num_samples` is below two, or if a forecast fails the
            checks of `pseval.model.sampling.forecast_batches`, such as the benchmark's length cap.
    """
    log = benchmark.validation
    prefix_refs = log.prefix_refs()

    # Score batch by batch, so only one batch of samples is held in memory
    scored_batches = []
    for batch in sampling.forecast_batches(
        model=model,
        log=log,
        prefix_refs=prefix_refs,
        num_samples=num_samples,
        max_suffix_length=benchmark.max_suffix_length,
        batch_size=batch_size,
    ):
        scored = [forecast.prefix_ref for forecast in batch]
        keys = pd.DataFrame(
            {
                'prefix_length': [prefix_ref.length for prefix_ref in scored],
                'suffix_length': [log.suffix_length(prefix_ref) for prefix_ref in scored],
            }
        )
        metrics = benchmark.scorer.score(log=log, forecasts=batch)
        scored_batches.append(pd.concat([keys, metrics], axis=1))
    return summary_lib.summarize(
        frame=pd.concat(scored_batches, ignore_index=True), names=list(catalog.METRIC_NAMES)
    )
