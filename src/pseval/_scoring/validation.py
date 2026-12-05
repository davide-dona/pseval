import pandas as pd
import torch

from pseval._benchmark import benchmark as benchmark_lib
from pseval._model import protocol, sampling
from pseval._scoring import batch as batch_lib
from pseval._scoring import summary as summary_lib
from pseval.metrics import _base as metrics_base


def validate(
    model: protocol.SuffixModel,
    benchmark: benchmark_lib.Benchmark,
    *,
    num_samples: int = 32,
    batch_size: int = 256,
    device: str | torch.device = 'cuda',
) -> summary_lib.Summary:
    """Score a model on every validation prefix.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        benchmark: The benchmark whose validation split to read.
        num_samples: Samples per prefix, at least two.
        batch_size: Prefixes per `sample` call.
        device: The device the signature kernels are solved on.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the validation prefixes.
        Which one selects the model is its author's choice.

    Raises:
        ValueError: If `num_samples` is below two, or if the model returns a forecast for another
            prefix, with another sample count, or with a sample longer than the benchmark's
            `max_suffix_length`.
    """
    device = torch.device(device)
    log = benchmark.validation
    scorer = batch_lib.Scorer.of(benchmark=benchmark, log=log)
    # Score batch by batch, so only one batch of samples is held in memory
    frames = [
        scorer.score(batch, device=device)
        for batch in sampling.forecast_batches(
            model=model,
            log=log,
            num_samples=num_samples,
            max_suffix_length=benchmark.generation_limits.max_suffix_length,
            batch_size=batch_size,
        )
    ]
    return summary_lib.summarize(
        frame=pd.concat(frames, ignore_index=True), names=metrics_base.metric_names()
    )
