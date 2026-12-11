import math
import pathlib

import tqdm

from pseval import _provenance as provenance_lib
from pseval._generation import store as generation_store
from pseval._model import protocol, sampling
from pseval._task import task as task_lib


def generate(
    model: protocol.SuffixModel,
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
        num_samples: Samples per prefix, at least two.
        batch_size: Prefixes per `sample` call.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If `num_samples` is below two, or if the model returns a forecast for another
            prefix, with another sample count, with a sample longer than the task's
            `max_suffix_length`, or with a sample whose inter-event times are not one finite,
            non-negative time per activity. Any earlier file at `path` is left as it was.
    """
    path = pathlib.Path(path)
    provenance = provenance_lib.Provenance(model=model_name, task=task.digest)

    # Read the test split and sample suffixes in batches.
    test = task_lib.read_test_split(task)
    prefix_refs = test.prefix_refs()
    batches = sampling.forecast_batches(
        model=model,
        log=test,
        prefix_refs=prefix_refs,
        num_samples=num_samples,
        max_suffix_length=task.max_suffix_length,
        batch_size=batch_size,
    )
    # forecast_batches is a generator, so we can write the file as we go,
    # without holding all forecasts in memory.
    with generation_store.GenerationsWriter(path=path, provenance=provenance) as writer:
        for batch in tqdm.tqdm(
            batches,
            total=math.ceil(len(prefix_refs) / batch_size),
            desc='Generating',
            unit='batch',
        ):
            writer.write(batch)
    return path
