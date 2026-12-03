import dataclasses
import multiprocessing
import os
import pathlib
from concurrent import futures

import numpy as np
import pandas as pd
import torch
import tqdm

from pseval import data
from pseval import record as record_lib
from pseval.benchmark import benchmark as benchmark_lib
from pseval.generation import store as generation_store
from pseval.metrics import scorer as scorer_lib
from pseval.scoring import store as scoring_store

# The most scoring processes started when none are asked for. Each opens its own CUDA context on
# the shared device and gets an equal share of its memory.
MAX_DEFAULT_WORKERS = 8


@dataclasses.dataclass(frozen=True)
class _Worker:
    """What one pool process holds for the whole of its life."""

    generations: generation_store.GenerationsReader
    test: data.Log
    scorer: scorer_lib.Scorer


# Set by `_init_worker` in each pool process and read by `_score_block` there.
_worker: _Worker


def _init_worker(
    generations: pathlib.Path,
    test: data.Log,
    scorer: scorer_lib.Scorer,
    processes: int,
) -> None:
    global _worker
    # Set a limit on the GPU memory fraction per process, to avoid OOM errors
    torch.cuda.set_per_process_memory_fraction(1 / processes)
    _worker = _Worker(
        generations=generation_store.GenerationsReader(generations),
        test=test,
        scorer=scorer,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _ScoredBlock:
    """The scores of one block of a generations file."""

    prefixes: list[data.Prefix]
    # [prefixes] The length of each prefix's observed suffix.
    suffix_lengths: np.ndarray
    # One row per prefix, one column per metric.
    metrics: pd.DataFrame


def _score_block(index: int) -> _ScoredBlock:
    """Score one block of the generations file, one scores row per prefix."""
    test, forecasts = _worker.test, _worker.generations.read_block(index)
    prefixes = [forecast.prefix for forecast in forecasts]
    return _ScoredBlock(
        prefixes=prefixes,
        suffix_lengths=np.fromiter(
            (len(test.suffix(prefix)) for prefix in prefixes), np.int64, len(prefixes)
        ),
        metrics=_worker.scorer.score(log=test, forecasts=forecasts),
    )


def score(
    generations: pathlib.Path,
    benchmark: benchmark_lib.Benchmark,
    *,
    path: pathlib.Path | None = None,
    workers: int | None = None,
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    The file must be one `pseval.generate` wrote on this benchmark, whose forecasts it checked, so
    they are trusted here. Observed suffixes are read from the benchmark. Each block is scored in a
    worker process; the scores file holds one row per prefix in file order, with every
    metric, and a record naming the model, the benchmark, and the generations file.

    Args:
        generations: The generations file, from `pseval.generate`.
        benchmark: The benchmark it was generated on.
        path: Destination, `scores.parquet` beside the generations by default. An existing file
            is replaced only once scoring succeeds.
        workers: Scoring processes, one per CPU up to `MAX_DEFAULT_WORKERS` when None.

    Returns:
        The scores file.

    Raises:
        ValueError: If the generations come from another benchmark. Any earlier file at `path` is
            left as it was.
    """
    path = generations.with_name('scores.parquet') if path is None else path
    with generation_store.GenerationsReader(generations) as file:
        file.record.require_input(role=record_lib.InputRole.BENCHMARK, expected=benchmark.digest)
        model_name = file.record.model_name
        num_blocks, num_prefixes = file.num_blocks, file.num_prefixes
    record = record_lib.Record(
        dataset=benchmark.dataset,
        model_name=model_name,
        inputs={
            record_lib.InputRole.BENCHMARK: benchmark.digest,
            record_lib.InputRole.GENERATIONS: record_lib.digest(generations),
        },
    )
    processes = workers if workers is not None else min(os.cpu_count() or 1, MAX_DEFAULT_WORKERS)
    with (
        scoring_store.ScoresWriter(path, record) as writer,
        tqdm.tqdm(total=num_prefixes, desc='Scoring', unit='prefix') as progress,
        # Spawned rather than forked, so each process can open its own CUDA context
        futures.ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(
                generations,
                benchmark_lib.read_test_set(benchmark).log,
                benchmark.scorer,
                processes,
            ),
        ) as executor,
    ):
        for block in executor.map(_score_block, range(num_blocks)):
            writer.write(
                prefixes=block.prefixes,
                suffix_lengths=block.suffix_lengths,
                metrics=block.metrics,
            )
            progress.update(len(block.prefixes))
    return path
