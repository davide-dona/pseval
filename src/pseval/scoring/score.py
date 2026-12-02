import dataclasses
import multiprocessing
import os
import pathlib
from concurrent import futures

import pandas as pd
import torch
import tqdm

from pseval import benchmark as benchmark_lib
from pseval import data
from pseval import record as record_lib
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
    num_samples: int
    test: data.Log
    scorer: scorer_lib.Scorer


# Set by `_init_worker` in each pool process and read by `_score_block` there.
_worker: _Worker


def _init_worker(
    generations: pathlib.Path,
    num_samples: int,
    test: data.Log,
    scorer: scorer_lib.Scorer,
    processes: int,
) -> None:
    global _worker
    # Set a limit on the GPU memory fraction per process, to avoid OOM errors
    torch.cuda.set_per_process_memory_fraction(1 / processes)
    _worker = _Worker(
        generations=generation_store.GenerationsReader(generations),
        num_samples=num_samples,
        test=test,
        scorer=scorer,
    )


def _score_block(block: int) -> pd.DataFrame:
    """Validate and score one row group, one scores row per prefix."""
    test, forecasts = _worker.test, _worker.generations.block(block)
    keys = pd.DataFrame(
        {
            'case_id': [prefix.case_id for prefix, _ in forecasts],
            'prefix_len': [prefix.length for prefix, _ in forecasts],
            'suffix_len': [len(test.suffix(prefix)) for prefix, _ in forecasts],
        }
    )
    scores = _worker.scorer.score(test, forecasts, num_samples=_worker.num_samples)
    return pd.concat([keys, scores], axis=1)


def score(
    generations: pathlib.Path,
    benchmark: benchmark_lib.Benchmark,
    *,
    path: pathlib.Path | None = None,
    workers: int | None = None,
) -> pathlib.Path:
    """Score a generations file and write the scores file.

    The file must come from this benchmark and answer every test prefix exactly once, each with
    the same draw count. Prefixes and observed suffixes are read from the benchmark. Each row group
    is scored in a worker process; the scores file holds one row per prefix in file order, with
    every metric, and a record naming the model, the benchmark, and the generations file.

    Args:
        generations: The generations file, from `pseval.generate` or written to its format.
        benchmark: The benchmark it was generated on.
        path: Destination, `scores.parquet` beside the generations by default. An existing file
            is replaced only once scoring succeeds.
        workers: Scoring processes, one per CPU up to `MAX_DEFAULT_WORKERS` when None.

    Returns:
        The scores file.

    Raises:
        ValueError: If the generations break the protocol contract. Any earlier file at `path` is
            left as it was.
    """
    path = generations.with_name('scores.parquet') if path is None else path
    with generation_store.GenerationsReader(generations) as file:
        file.record.require_input('benchmark', benchmark.digest)
        label, blocks, num_prefixes = file.record.label, file.blocks, file.num_prefixes
        prefixes = file.prefixes()
        num_samples = file.num_samples()
    test = benchmark._test()
    if len(set(prefixes)) != len(prefixes) or set(prefixes) != set(test.prefixes()):
        raise ValueError('The generations must answer every test prefix exactly once')
    record = record_lib.Record(
        dataset=benchmark.dataset,
        label=label,
        inputs={'benchmark': benchmark.digest, 'generations': record_lib.digest(generations)},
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
            initargs=(generations, num_samples, test, benchmark.scorer, processes),
        ) as executor,
    ):
        for block in executor.map(_score_block, range(blocks)):
            writer.write(block)
            progress.update(len(block))
    return path
