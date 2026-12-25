import torch

from suffixeval import _validation as validation
from suffixeval._scoring import summary as summary_lib
from suffixeval._task import task as task_lib
from suffixeval.probabilistic import _model as model_lib
from suffixeval.probabilistic import _sampling as sampling
from suffixeval.probabilistic._metrics import metrics as metrics_lib


def validate(
    model: model_lib.SuffixModel,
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
        num_samples: Samples per prefix, at least one.
        batch_size: Prefixes per `sample` call.
        score_batch_size: Forecasts per signature kernel solve, at least one.
        device: The device the signature kernels are solved on.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the scored prefixes.
        Which one selects the model is its author's choice.

    Raises:
        ValueError: If `max_prefixes` is below one, if `num_samples` is below one, or if the
            model returns a forecast for another prefix, with another sample count, with a
            sample longer than the task's `max_suffix_length`, or with a sample whose
            inter-event times are not one finite, non-negative time per activity, or if
            `score_batch_size` is below one.
    """
    return validation.summarize_validation(
        answer_prefixes=sampling.sampler(model, num_samples=num_samples),
        task=task,
        metrics=metrics_lib.Metrics.of(task=task, device=torch.device(device)),
        max_prefixes=max_prefixes,
        seed=seed,
        batch_size=batch_size,
        score_batch_size=score_batch_size,
    )
