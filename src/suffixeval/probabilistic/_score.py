import pathlib

import torch

from suffixeval._scoring import score as scoring
from suffixeval._scoring import scorer as scorer_lib
from suffixeval._task import task as task_lib
from suffixeval.probabilistic import _generations as generations_lib
from suffixeval.probabilistic import _workers as workers_lib
from suffixeval.probabilistic._metrics import metrics as metrics_lib


def score(
    generations: str | pathlib.Path,
    task: task_lib.Task,
    path: str | pathlib.Path,
    *,
    score_batch_size: int = 256,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    Args:
        generations: The generations file, from `suffixeval.probabilistic.generate`.
        task: The task it was generated on.
        path: Destination file. An existing file is replaced only once scoring succeeds.
        score_batch_size: Forecasts per signature kernel solve, at least one.
        workers: Scoring processes, one per CPU up to 8 when None.
        device: The device the signature kernels are solved on.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If the file is not a probabilistic generations file or comes from another
            task, or `score_batch_size` is below one. Any earlier file at `path` is left as it was.
    """
    generations, path = pathlib.Path(generations), pathlib.Path(path)
    device = torch.device(device)
    # Ensure a positive batch size, so the scorer can always score at least one forecast.
    if score_batch_size < 1:
        raise ValueError(f'score_batch_size must be at least one, got {score_batch_size}')

    with generations_lib.GenerationsReader(generations) as reader:
        scorer = scorer_lib.Scorer.of(
            metrics=metrics_lib.Metrics.of(task=task, device=device),
            log=task_lib.read_test_split(task),
        )
        with workers_lib.Workers(scorer=scorer, device=device, workers=workers) as pool:
            scoring.write_scores(
                reader=reader,
                task=task,
                path=path,
                generations=generations,
                names=metrics_lib.NAMES,
                score_batches=pool.score,
                score_batch_size=score_batch_size,
            )
    return path
