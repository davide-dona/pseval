import pyarrow as pa
import torch

from pseval._model import protocol, sampling
from pseval._scoring import batch as batch_lib
from pseval._scoring import summary as summary_lib
from pseval._task import task as task_lib


def validate(
    model: protocol.SuffixModel,
    task: task_lib.Task,
    *,
    num_samples: int = 32,
    batch_size: int = 256,
    device: str | torch.device = 'cuda',
) -> summary_lib.Summary:
    """Score a model on every validation prefix.

    Args:
        model: The model to score, its `sample` called on validation prefixes only.
        task: The task whose validation split to read.
        num_samples: Samples per prefix, at least two.
        batch_size: Prefixes per `sample` call.
        device: The device the signature kernels are solved on.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the validation prefixes.
        Which one selects the model is its author's choice.

    Raises:
        ValueError: If `num_samples` is below two, or if the model returns a forecast for another
            prefix, with another sample count, with a sample longer than the task's
            `max_suffix_length`, or with a sample whose inter-event times are not one finite,
            non-negative time per activity.
    """
    device = torch.device(device)
    log = task.validation
    scorer = batch_lib.Scorer.of(task=task, log=log)
    # Score batch by batch, so only one batch of samples is held in memory
    tables = [
        scorer.score(batch, device=device)
        for batch in sampling.forecast_batches(
            model=model,
            log=log,
            num_samples=num_samples,
            max_suffix_length=task.max_suffix_length,
            batch_size=batch_size,
        )
    ]
    return summary_lib.summarize(pa.concat_tables(tables).to_pandas())
