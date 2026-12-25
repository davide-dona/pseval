import pathlib

from suffixeval import _provenance as provenance_lib
from suffixeval._generation import generate as generation
from suffixeval._task import task as task_lib
from suffixeval.probabilistic import _generations as generations_lib
from suffixeval.probabilistic import _model as model_lib
from suffixeval.probabilistic import _sampling as sampling


def generate(
    model: model_lib.SuffixModel,
    task: task_lib.Task,
    path: str | pathlib.Path,
    *,
    model_name: str,
    num_samples: int = 100,
    batch_size: int = 256,
) -> pathlib.Path:
    """Sample suffixes for every test prefix and write the generations file.

    Args:
        model: The trained model.
        task: The task to generate on.
        path: Destination file. An existing file is replaced only once generation succeeds.
        model_name: The model's name, stored in the provenance of the generations and their scores.
        num_samples: Samples per prefix, at least one.
        batch_size: Prefixes per `sample` call.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If `num_samples` is below one, or if the model returns a forecast for another
            prefix, with another sample count, with a sample longer than the task's
            `max_suffix_length`, or with a sample whose inter-event times are not one finite,
            non-negative time per activity. Any earlier file at `path` is left as it was.
    """
    path = pathlib.Path(path)
    generation.write_generations(
        answer_prefixes=sampling.sampler(model, num_samples=num_samples),
        task=task,
        generations_writer=generations_lib.GenerationsWriter(
            path=path,
            provenance=provenance_lib.Provenance(model=model_name, task=task.digest),
        ),
        batch_size=batch_size,
    )
    return path
