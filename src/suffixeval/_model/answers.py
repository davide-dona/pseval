from collections.abc import Callable, Iterator, Sequence
from typing import Protocol

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib

# A suffix predicted by a model rather than read from the log.
PredictedSuffix = case_lib.Suffix


class Answer(Protocol):
    """What a model returns for one prefix, whatever the setting it is evaluated in."""

    @property
    def prefix_ref(self) -> log_lib.PrefixRef:
        """The prefix the answer continues."""
        ...

    @property
    def suffixes(self) -> Sequence[PredictedSuffix]:
        """Every suffix the answer holds, at least one."""
        ...


# Asks a model about a batch of observed prefixes, one answer per prefix in batch order.
type AnswerPrefixes[A: Answer] = Callable[[Sequence[case_lib.Prefix]], list[A]]


def answer_batches[A: Answer](
    answer_prefixes: AnswerPrefixes[A],
    log: log_lib.Log,
    prefix_refs: Sequence[log_lib.PrefixRef],
    *,
    max_suffix_length: int,
    batch_size: int,
) -> Iterator[list[A]]:
    """Collect a model's answers for prefixes of a log, one batch at a time.

    The prefixes are sorted by length and cut into batches of `batch_size`.
    Every batch is checked before it is yielded.

    Args:
        answer_prefixes: Asks the model about one batch.
        log: The split the prefixes are taken from.
        prefix_refs: The prefixes to ask about, scored prefixes of `log`.
        max_suffix_length: The most events a predicted suffix may hold.
        batch_size: Prefixes per call of `answer_prefixes`.

    Yields:
        list[A]: Each batch's answers, in batch order.

    Raises:
        ValueError: On an answer count or order other than the batch's prefixes, a suffix longer
            than `max_suffix_length`, or a suffix whose inter-event times are not one finite,
            non-negative time per activity.
    """
    # Sort the prefixes by length so that the model can batch them efficiently.
    ordered = sorted(prefix_refs, key=lambda prefix_ref: prefix_ref.length)

    for start in range(0, len(ordered), batch_size):
        batch_refs = ordered[start : start + batch_size]
        answers = answer_prefixes([log.prefix(prefix_ref) for prefix_ref in batch_refs])
        # Check that the model answered each prefix
        if len(answers) != len(batch_refs):
            raise ValueError(f'{len(answers)} answers for {len(batch_refs)} prefixes')
        # Check that each answer is well-formed
        for prefix_ref, answer in zip(batch_refs, answers, strict=True):
            _check_answer(prefix_ref=prefix_ref, answer=answer, max_suffix_length=max_suffix_length)
        yield answers


def _check_answer(prefix_ref: log_lib.PrefixRef, answer: Answer, *, max_suffix_length: int) -> None:
    """Check that one answer continues `prefix_ref` with well-formed suffixes.

    Args:
        prefix_ref: The prefix the model was asked about.
        answer: The answer it returned.
        max_suffix_length: The most events a suffix may hold.

    Raises:
        ValueError: If the answer continues another prefix, or holds a suffix longer than
            `max_suffix_length` or whose inter-event times are not one finite, non-negative time
            per activity.
    """
    if answer.prefix_ref != prefix_ref:
        raise ValueError(f'The answer for {prefix_ref} continues {answer.prefix_ref}')
    for suffix in answer.suffixes:
        if len(suffix) > max_suffix_length:
            raise ValueError(
                f'{prefix_ref} has a suffix longer than the cap of {max_suffix_length}'
            )
        minutes = suffix.inter_event_minutes
        if suffix.activities.ndim != 1 or minutes.shape != suffix.activities.shape:
            raise ValueError(f'{prefix_ref} has a suffix without one time per activity')
        if not np.isfinite(minutes).all() or (minutes < 0).any():
            raise ValueError(f'{prefix_ref} has a negative or non-finite inter-event time')
