import math

import tqdm

from suffixeval import _artifact as artifact
from suffixeval._model import answers as answers_lib
from suffixeval._task import task as task_lib


def write_generations[A: answers_lib.Answer](
    answer_prefixes: answers_lib.AnswerPrefixes[A],
    task: task_lib.Task,
    generations_writer: artifact.ArtifactWriter[A],
    *,
    batch_size: int,
) -> None:
    """Ask a model about every test prefix and write its answers as a generations file.

    Args:
        answer_prefixes: Asks the model about one batch.
        task: The task to generate on.
        generations_writer: The generations file, not entered yet.
        batch_size: Prefixes per call of `answer_prefixes`.

    Raises:
        ValueError: If an answer fails a check. Any earlier file is left as it was.
    """
    test = task_lib.read_test_split(task)
    prefix_refs = test.prefix_refs()
    batches = answers_lib.answer_batches(
        answer_prefixes=answer_prefixes,
        log=test,
        prefix_refs=prefix_refs,
        max_suffix_length=task.max_suffix_length,
        batch_size=batch_size,
    )
    # answer_batches is a generator, so the file is written as the model answers, without holding
    # every answer in memory.
    with generations_writer as writer:
        for batch in tqdm.tqdm(
            batches,
            total=math.ceil(len(prefix_refs) / batch_size),
            desc='Generating',
            unit='batch',
        ):
            writer.write(batch)
