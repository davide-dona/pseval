from suffixeval import _validation as validation
from suffixeval._scoring import summary as summary_lib
from suffixeval._task import task as task_lib
from suffixeval.point import _model as model_lib
from suffixeval.point._metrics import metrics as metrics_lib


def validate(
    model: model_lib.SuffixModel,
    task: task_lib.Task,
    *,
    max_prefixes: int | None = None,
    seed: int = 0,
    batch_size: int = 256,
) -> summary_lib.Summary:
    """Score a model on the validation prefixes, every one or a fixed random subset.

    Args:
        model: The model to score, its `predict` called on validation prefixes only.
        task: The task whose validation split to read.
        max_prefixes: How many validation prefixes to score, drawn uniformly without
            replacement, so that every call with the same `seed` scores the same ones. Every
            prefix when None or when the split holds no more.
        seed: Seed of the subset of prefixes, unused when every prefix is scored.
        batch_size: Prefixes per `predict` call, and predictions scored at once.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the scored prefixes.
        Which one selects the model is its author's choice.

    Raises:
        ValueError: If `max_prefixes` is below one, or if the model returns a prediction for
            another prefix, with a suffix longer than the task's `max_suffix_length`, or with a
            suffix whose inter-event times are not one finite, non-negative time per activity.
    """
    return validation.summarize_validation(
        answer_prefixes=model.predict,
        task=task,
        metrics=metrics_lib.Metrics.of(task),
        max_prefixes=max_prefixes,
        seed=seed,
        batch_size=batch_size,
        score_batch_size=batch_size,
    )
