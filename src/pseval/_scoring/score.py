import dataclasses
import multiprocessing
import os
import pathlib
from concurrent import futures

import pandas as pd
import torch
import tqdm

from pseval import _provenance as provenance_lib
from pseval._benchmark import benchmark as benchmark_lib
from pseval._benchmark.components import declare as declare_lib
from pseval._benchmark.components import time_scale as time_scale_lib
from pseval._benchmark.components import vocabulary as vocabulary_lib
from pseval._generation import store as generation_store
from pseval._log import log as log_lib
from pseval._scoring import batch as batch_lib
from pseval._scoring import store as scoring_store

# The most scoring processes started when none are asked for. On a CUDA device, each opens its own
# CUDA context there and gets an equal share of its memory.
MAX_DEFAULT_WORKERS = 8


@dataclasses.dataclass(frozen=True)
class _Worker:
    """What one pool process holds for the whole of its life."""

    generations: generation_store.GenerationsReader
    test: log_lib.Log
    vocabulary: vocabulary_lib.Vocabulary
    declare: declare_lib.DeclareModel
    time_scale: time_scale_lib.TimeScale
    device: torch.device


# Set by `_init_worker` in each pool process and read by `_score_block` there.
_worker: _Worker


def _init_worker(
    generations: pathlib.Path,
    test: log_lib.Log,
    vocabulary: vocabulary_lib.Vocabulary,
    declare: declare_lib.DeclareModel,
    time_scale: time_scale_lib.TimeScale,
    device: torch.device,
    processes: int,
) -> None:
    global _worker
    if device.type == 'cuda':
        # Each process gets an equal share of the device memory, so none runs out of it.
        torch.cuda.set_per_process_memory_fraction(1 / processes, device)
    _worker = _Worker(
        generations=generation_store.GenerationsReader(generations),
        test=test,
        vocabulary=vocabulary,
        declare=declare,
        time_scale=time_scale,
        device=device,
    )


def _scored_columns(test: log_lib.Log) -> log_lib.Log:
    """The test split reduced to what scoring reads, so each worker is sent only that.

    Args:
        test: The test split.

    Returns:
        log_lib.Log: The same cases, events, and scored prefixes, holding only the case ids, the
        activities, and the inter-event minutes.
    """
    return log_lib.Log(
        cases=test.cases()[['case_id']],
        events=test.events()[['activity', 'inter_event_minutes']],
        case_offsets=test.case_offsets(),
        shortest_prefix_lengths=test.shortest_prefix_lengths(),
    )


def _score_block(index: int) -> pd.DataFrame:
    """Score one block of the generations file, one scores row per prefix."""
    return batch_lib.score_batch(
        vocabulary=_worker.vocabulary,
        declare=_worker.declare,
        time_scale=_worker.time_scale,
        log=_worker.test,
        forecasts=_worker.generations.read_block(index),
        device=_worker.device,
    )


def score(
    generations: str | pathlib.Path,
    benchmark: benchmark_lib.Benchmark,
    path: str | pathlib.Path,
    *,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    The file must be one `pseval.generate` wrote on this benchmark, whose forecasts it checked, so
    they are trusted here. Observed suffixes are read from the benchmark. Each block is scored in a
    worker process; the scores file holds one row per prefix in file order, with every
    metric, and a provenance naming the model, the benchmark, and the generations file.

    Args:
        generations: The generations file, from `pseval.generate`.
        benchmark: The benchmark it was generated on.
        path: Destination file. An existing file is replaced only once scoring succeeds.
        workers: Scoring processes, one per CPU up to 8 when None.
        device: The device the signature kernels are solved on.

    Returns:
        pathlib.Path: `path`.

    Raises:
        ValueError: If the generations come from another benchmark. Any earlier file at `path` is
            left as it was.
    """
    generations, path = pathlib.Path(generations), pathlib.Path(path)
    device = torch.device(device)
    with generation_store.GenerationsReader(generations) as file:
        file.provenance.require_benchmark_digest(benchmark.digest)
        model = file.provenance.model
        num_blocks, num_prefixes = file.num_blocks, file.num_prefixes
    provenance = provenance_lib.Provenance(
        model=model,
        benchmark=benchmark.digest,
        generations=provenance_lib.digest(generations),
    )
    processes = workers if workers is not None else min(os.cpu_count() or 1, MAX_DEFAULT_WORKERS)
    with (
        scoring_store.ScoresWriter(path, provenance) as writer,
        tqdm.tqdm(total=num_prefixes, desc='Scoring', unit='prefix') as progress,
        # Spawned rather than forked, so each process can open its own CUDA context.
        futures.ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(
                generations,
                _scored_columns(benchmark_lib.read_test_split(benchmark)),
                benchmark.vocabulary,
                benchmark_lib.component(benchmark=benchmark, kind=declare_lib.DeclareModel),
                benchmark_lib.component(benchmark=benchmark, kind=time_scale_lib.TimeScale),
                device,
                processes,
            ),
        ) as executor,
    ):
        for block in executor.map(_score_block, range(num_blocks)):
            writer.write(block)
            progress.update(len(block))
    return path
