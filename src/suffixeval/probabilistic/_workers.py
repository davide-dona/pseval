import collections
import multiprocessing
import os
from collections.abc import Iterable, Iterator, Sequence
from concurrent import futures
from typing import Self

import torch

from suffixeval._scoring import scorer as scorer_lib
from suffixeval.probabilistic import _forecast as forecast_lib

# The most scoring processes started when none are asked for. On a CUDA device, each opens its own
# CUDA context there and gets an equal share of its memory, which bounds the forecasts it can
# score in one batch.
_MAX_DEFAULT_WORKERS = 8

# Set by `_init_worker` in each pool process and read by `_score_batch` there.
_scorer: scorer_lib.Scorer[forecast_lib.Forecast]


def _init_worker(
    scorer: scorer_lib.Scorer[forecast_lib.Forecast], device: torch.device, processes: int
) -> None:
    global _scorer
    if device.type == 'cuda':
        # Each process gets an equal share of the device memory, so none runs out of it.
        torch.cuda.set_per_process_memory_fraction(1 / processes, device)
    _scorer = scorer


def _score_batch(forecasts: Sequence[forecast_lib.Forecast]) -> list[scorer_lib.Score]:
    """Score one batch with the scorer of the pool process it runs in.

    The pool pickles a submitted callable by reference, so this module-level function sends only
    the batch. Submitting `scorer.score` instead would pickle the whole scorer with every batch.
    """
    return _scorer.score(forecasts)


class Workers:
    """Pool of processes scoring batches of forecasts in parallel."""

    def __init__(
        self,
        scorer: scorer_lib.Scorer[forecast_lib.Forecast],
        device: torch.device,
        workers: int | None,
    ) -> None:
        """
        Args:
            scorer: The scorer of the split the forecasts were sampled on.
            device: The device the signature kernels are solved on.
            workers: Scoring processes, one per CPU up to `_MAX_DEFAULT_WORKERS` when None.
        """
        self._processes = (
            workers if workers is not None else min(os.cpu_count() or 1, _MAX_DEFAULT_WORKERS)
        )
        # Each process limits its memory on one indexed device, so a bare `cuda` resolves to the
        # current device, the one it names in this process.
        if device.type == 'cuda' and device.index is None:
            device = torch.device(type='cuda', index=torch.cuda.current_device())
        self._executor = futures.ProcessPoolExecutor(
            max_workers=self._processes,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(scorer, device, self._processes),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._executor.shutdown(cancel_futures=True)

    def score(
        self, batches: Iterable[Sequence[forecast_lib.Forecast]]
    ) -> Iterator[list[scorer_lib.Score]]:
        """Score every batch, yielding each batch's scores in input order.

        Args:
            batches: The batches of forecasts to score, each at least one forecast.

        Yields:
            list[scorer_lib.Score]: The scores of one batch, in input order, batches in input
            order. A batch that fails raises its error here.
        """
        # Create a queue of pending batches
        pending: collections.deque[futures.Future[list[scorer_lib.Score]]] = collections.deque()
        for batch in batches:
            # Limit the size of the queue to avoid using too much memory
            if len(pending) == 2 * self._processes:
                yield pending.popleft().result()
            pending.append(self._executor.submit(_score_batch, batch))
        while pending:
            yield pending.popleft().result()
