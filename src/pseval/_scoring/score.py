import dataclasses
import multiprocessing
import os
import pathlib
from concurrent import futures

import torch
import tqdm

from pseval import _provenance as provenance_lib
from pseval._generation import store as generation_store
from pseval._scoring import scorer as scorer_lib
from pseval._scoring import store as scoring_store
from pseval._task import task as task_lib
from pseval.metrics import _score as score_lib

# The most scoring processes started when none are asked for. On a CUDA device, each opens its own
# CUDA context there and gets an equal share of its memory.
MAX_DEFAULT_WORKERS = 8


@dataclasses.dataclass(frozen=True)
class _Worker:
    """What one pool process holds for the whole of its life."""

    generations: generation_store.GenerationsReader
    scorer: scorer_lib.Scorer


# Set by `_init_worker` in each pool process and read by `_score_block` there.
_worker: _Worker


def _init_worker(
    generations: pathlib.Path, scorer: scorer_lib.Scorer, device: torch.device, processes: int
) -> None:
    global _worker
    if device.type == 'cuda':
        # Each process gets an equal share of the device memory, so none runs out of it.
        torch.cuda.set_per_process_memory_fraction(1 / processes, device)
    _worker = _Worker(generations=generation_store.GenerationsReader(generations), scorer=scorer)


def _score_block(index: int) -> list[score_lib.Score]:
    """Score one block of the generations file, one score per prefix."""
    return _worker.scorer.score(_worker.generations.read_block(index))


def score(
    generations: str | pathlib.Path,
    task: task_lib.Task,
    path: str | pathlib.Path,
    *,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    The file must be one `pseval.generate` wrote on this task, whose forecasts it checked, so
    they are trusted here. Observed suffixes are read from the task. Each block is scored in a
    worker process and written as one block of the scores file, which holds one score per
    prefix in file order and a provenance naming the model, the task, and the generations file.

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
    provenance = provenance_lib.Provenance(
        model=model,
        task=task.digest,
        generations=provenance_lib.digest(generations),
    )
    processes = workers if workers is not None else min(os.cpu_count() or 1, MAX_DEFAULT_WORKERS)
    scorer = scorer_lib.Scorer.of(task=task, log=task_lib.read_test_split(task), device=device)
    with (
        scoring_store.ScoresWriter(path=path, provenance=provenance) as writer,
        tqdm.tqdm(total=num_prefixes, desc='Scoring', unit='prefix') as progress,
        # Spawned rather than forked, so each process can open its own CUDA context.
        futures.ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(generations, scorer, device, processes),
        ) as executor,
    ):
        # Blocks come back in file order, and each is written as one block once scored.
        for scores in executor.map(_score_block, range(num_blocks)):
            writer.write(scores)
            progress.update(len(scores))
    return path
