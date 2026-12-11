import dataclasses
import multiprocessing
import os
import pathlib
from collections.abc import Iterator
from concurrent import futures
from typing import Self

import torch

from pseval._generation import store as generation_store
from pseval._scoring import scorer as scorer_lib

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


def _score_block(index: int) -> list[scorer_lib.Score]:
    """Interface between the pool and the scorer, scoring one block of the generations file."""
    return _worker.scorer.score(_worker.generations.read_block(index))


class Workers:
    """Pool of processes scoring blocks of a generations file in parallel."""

    def __init__(
        self,
        generations: pathlib.Path,
        scorer: scorer_lib.Scorer,
        device: torch.device,
        workers: int | None,
    ) -> None:
        """
        Args:
            generations: The generations file whose blocks are scored.
            scorer: The scorer of the split the generations were sampled on.
            device: The device the signature kernels are solved on.
            workers: Scoring processes, one per CPU up to `MAX_DEFAULT_WORKERS` when None.
        """
        processes = (
            workers if workers is not None else min(os.cpu_count() or 1, MAX_DEFAULT_WORKERS)
        )
        self._executor = futures.ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(generations, scorer, device, processes),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._executor.shutdown(cancel_futures=True)

    def scored_blocks(self, num_blocks: int) -> Iterator[list[scorer_lib.Score]]:
        """Score every block of the generations file.

        Args:
            num_blocks: How many blocks the generations file holds.

        Yields:
            list[scorer_lib.Score]: The scores of one block, one per prefix, blocks in file order.
        """
        yield from self._executor.map(_score_block, range(num_blocks))
