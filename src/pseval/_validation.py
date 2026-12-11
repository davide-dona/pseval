import itertools

import numpy as np
import torch

from pseval._model import protocol, sampling
from pseval._scoring import scorer as scorer_lib
from pseval._scoring import summary as summary_lib
from pseval._task import task as task_lib


def validate(
    model: protocol.SuffixModel,
    task: task_lib.Task,
    *,
    max_prefixes: int | None = None,
    seed: int = 0,
    num_samples: int = 32,
    batch_size: int = 256,
    score_batch_size: int = 256,
    device: str | torch.device = 'cuda',
) -> summary_lib.Summary:
    """Score a model on the validation prefixes, every one or a fixed random subset.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        task: The task whose validation split to read.
        max_prefixes: How many validation prefixes to score, drawn uniformly without
            replacement, so that every call with the same `seed` scores the same ones. Every
            prefix when None or when the split holds no more.
        seed: Seed of the subset of prefixes, unused when every prefix is scored. The model's
            samples depend on its own randomness only.
        num_samples: Samples per prefix, at least two.
        batch_size: Prefixes per `sample` call.
        score_batch_size: Forecasts per signature kernel solve, at least one.
        device: The device the signature kernels are solved on.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the scored prefixes.
        Which one selects the model is its author's choice.

    Raises:
        ValueError: If `max_prefixes` is below one, if `num_samples` is below two, or if the
            model returns a forecast for another prefix, with another sample count, with a
            sample longer than the task's `max_suffix_length`, or with a sample whose
            inter-event times are not one finite, non-negative time per activity, or if
            `score_batch_size` is below one.
    """
    if max_prefixes is not None and max_prefixes < 1:
        raise ValueError(f'max_prefixes must be at least one, got {max_prefixes}')
    if score_batch_size < 1:
        raise ValueError(f'score_batch_size must be at least one, got {score_batch_size}')
    log = task.validation
    prefix_refs = log.prefix_refs()
    if max_prefixes is not None and max_prefixes < len(prefix_refs):
        # Drawn from the prefixes in log order, so one seed draws the same ones on every call.
        drawn = np.random.default_rng(seed).choice(
            len(prefix_refs), size=max_prefixes, replace=False
        )
        prefix_refs = [prefix_refs[index] for index in drawn]
    scorer = scorer_lib.Scorer.of(task=task, log=log, device=torch.device(device))
    forecasts = itertools.chain.from_iterable(
        sampling.forecast_batches(
            model=model,
            log=log,
            prefix_refs=prefix_refs,
            num_samples=num_samples,
            max_suffix_length=task.max_suffix_length,
            batch_size=batch_size,
        )
    )
    # Sampling and scoring both stream, so at most one batch of each is held in memory.
    return summary_lib.Summary.of(
        score
        for batch in itertools.batched(forecasts, score_batch_size, strict=False)
        for score in scorer.score(batch)
    )
