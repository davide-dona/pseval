import itertools

import numpy as np

from suffixeval._metrics import metric_set
from suffixeval._model import answers as answers_lib
from suffixeval._scoring import scorer as scorer_lib
from suffixeval._scoring import summary as summary_lib
from suffixeval._task import task as task_lib


def summarize_validation[A: answers_lib.Answer](
    answer_prefixes: answers_lib.AnswerPrefixes[A],
    task: task_lib.Task,
    metrics: metric_set.MetricSet[A],
    *,
    max_prefixes: int | None,
    seed: int,
    batch_size: int,
    score_batch_size: int,
) -> summary_lib.Summary:
    """Score a model on the validation prefixes, every one or a fixed random subset.

    Args:
        answer_prefixes: Asks the model about one batch.
        task: The task whose validation split to read.
        metrics: The metrics to compute.
        max_prefixes: How many validation prefixes to score, drawn uniformly without
            replacement. Every prefix when None or when the split holds no more.
        seed: Seed of the subset of prefixes, unused when every prefix is scored.
        batch_size: Prefixes per call of `answer_prefixes`.
        score_batch_size: Answers scored at once.

    Returns:
        summary_lib.Summary: Every metric's equal-weight mean over the scored prefixes.

    Raises:
        ValueError: If `max_prefixes` or `score_batch_size` is below one, or if an answer fails a
            check.
    """
    if max_prefixes is not None and max_prefixes < 1:
        raise ValueError(f'max_prefixes must be at least one, got {max_prefixes}')
    if score_batch_size < 1:
        raise ValueError(f'score_batch_size must be at least one, got {score_batch_size}')
    log = task.validation
    prefix_refs = log.prefix_refs()
    if max_prefixes is not None and max_prefixes < len(prefix_refs):
        # Drawn from the prefixes in log order, so one seed draws the same ones on every call.
        drawn = np.random.default_rng(seed).choice(
            len(prefix_refs), size=max_prefixes, replace=False
        )
        prefix_refs = [prefix_refs[index] for index in drawn]
    scorer = scorer_lib.Scorer.of(metrics=metrics, log=log)
    answers = itertools.chain.from_iterable(
        answers_lib.answer_batches(
            answer_prefixes=answer_prefixes,
            log=log,
            prefix_refs=prefix_refs,
            max_suffix_length=task.max_suffix_length,
            batch_size=batch_size,
        )
    )
    # Answering and scoring both stream, so at most one batch of each is held in memory.
    return summary_lib.Summary.of(
        score
        for batch in itertools.batched(answers, score_batch_size, strict=False)
        for score in scorer.score(batch)
    )
