import pathlib

from suffixeval._scoring import score as scoring
from suffixeval._scoring import scorer as scorer_lib
from suffixeval._task import task as task_lib
from suffixeval.point import _generations as generations_lib
from suffixeval.point._metrics import metrics as metrics_lib


def score(
    generations: str | pathlib.Path, task: task_lib.Task, path: str | pathlib.Path
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    Args:
        generations: The generations file, from `suffixeval.point.generate`.
        task: The task it was generated on.
        path: Destination file. An existing file is replaced only once scoring succeeds.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If the file is not a point generations file or comes from another task. Any
            earlier file at `path` is left as it was.
    """
    generations, path = pathlib.Path(generations), pathlib.Path(path)
    with generations_lib.GenerationsReader(generations) as reader:
        scorer = scorer_lib.Scorer.of(
            metrics=metrics_lib.Metrics.of(task), log=task_lib.read_test_split(task)
        )
        scoring.write_scores(
            reader=reader,
            task=task,
            path=path,
            generations=generations,
            names=metrics_lib.NAMES,
            # One suffix per prefix is cheap to score, so this process scores every batch.
            score_batches=lambda batches: map(scorer.score, batches),
            score_batch_size=1024,
        )
    return path
