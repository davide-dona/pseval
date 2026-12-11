import pathlib

import torch
import tqdm

from pseval import _provenance as provenance_lib
from pseval._generation import store as generation_store
from pseval._scoring import scorer as scorer_lib
from pseval._scoring import store as scoring_store
from pseval._scoring import workers as workers_lib
from pseval._task import task as task_lib


def score(
    generations: str | pathlib.Path,
    task: task_lib.Task,
    path: str | pathlib.Path,
    *,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    Args:
        generations: The generations file, from `pseval.generate`.
        task: The task it was generated on.
        path: Destination file. An existing file is replaced only once scoring succeeds.
        workers: Scoring processes, one per CPU up to 8 when None.
        device: The device the signature kernels are solved on.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If the generations come from another task. Any earlier file at `path` is
            left as it was.
    """
    generations, path = pathlib.Path(generations), pathlib.Path(path)
    device = torch.device(device)

    with generation_store.GenerationsReader(generations) as file:
        file.provenance.require_task_digest(task.digest)
        model = file.provenance.model
        num_blocks, num_prefixes = file.num_blocks, file.num_prefixes
    score_provenance = provenance_lib.Provenance(
        model=model,
        task=task.digest,
        generations=provenance_lib.digest(generations),
    )
    scorer = scorer_lib.Scorer.of(task=task, log=task_lib.read_test_split(task), device=device)

    with (
        scoring_store.ScoresWriter(path=path, provenance=score_provenance) as writer,
        tqdm.tqdm(total=num_prefixes, desc='Scoring', unit='prefix') as progress,
        workers_lib.Workers(
            generations=generations, scorer=scorer, device=device, workers=workers
        ) as pool,
    ):
        # Blocks come back in file order, and each is written as one block once scored.
        for scores in pool.scored_blocks(num_blocks):
            writer.write(scores)
            progress.update(len(scores))
    return path
