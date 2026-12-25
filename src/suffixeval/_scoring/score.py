import pathlib
from collections.abc import Callable, Iterable, Iterator

import tqdm

from suffixeval import _artifact as artifact
from suffixeval import _provenance as provenance_lib
from suffixeval._model import answers as answers_lib
from suffixeval._scoring import scorer as scorer_lib
from suffixeval._scoring import store as scoring_store
from suffixeval._task import task as task_lib


def write_scores[A: answers_lib.Answer](
    reader: artifact.ArtifactReader[A],
    task: task_lib.Task,
    path: pathlib.Path,
    *,
    generations: pathlib.Path,
    names: tuple[str, ...],
    score_batches: Callable[[Iterator[list[A]]], Iterable[list[scorer_lib.Score]]],
    score_batch_size: int,
) -> None:
    """Score an open generations file and write the scores file.

    Args:
        reader: The generations file, open.
        task: The task it was generated on.
        path: Destination file. An existing file is replaced only once scoring succeeds.
        generations: The path of the generations file, whose digest the scores record.
        names: The name of each metric, in column order.
        score_batches: Scores batches of answers, giving each batch's scores in input order.
        score_batch_size: Answers per batch, at least one.

    Raises:
        ValueError: If the generations come from another task. Any earlier file at `path` is left
            as it was.
    """
    reader.provenance.require_task_digest(task.digest)
    provenance = provenance_lib.Provenance(
        model=reader.provenance.model,
        task=task.digest,
        generations=provenance_lib.digest(generations),
    )
    with (
        scoring_store.ScoresWriter(path=path, provenance=provenance, names=names) as writer,
        tqdm.tqdm(total=reader.num_prefixes, desc='Scoring', unit='prefix') as progress,
    ):
        # Scored batches come back in file order, and each is written once scored.
        for scores in score_batches(reader.batches(score_batch_size)):
            writer.write(scores)
            progress.update(len(scores))
