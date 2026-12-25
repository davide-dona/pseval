from collections.abc import Sequence

import numpy as np

from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib
from suffixeval._task import task as task_lib
from suffixeval.baselines import _suffix_pool as suffix_pool
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic import _model as model_lib


class BackoffMatching(model_lib.SuffixModel):
    """The backoff matching baseline, which samples the suffixes of the train prefixes ending in
    the longest run of the forecast prefix's last activities that enough of them share.

    A train prefix matches the last `k` activities of a prefix when its own last `k` activities
    are the same. The baseline tries `k` from the whole prefix down to zero and keeps the first
    `k` that at least `min_matches` train prefixes match; at zero every train prefix matches, as
    in `Unconditional`.
    """

    def __init__(self, task: task_lib.Task, *, min_matches: int, seed: int) -> None:
        """Collect the suffix of every train prefix and the activities leading to it
        in the train split of the task.

        Args:
            task: The task whose train split the baseline copies.
            min_matches: The fewest train prefixes a context must match to be used, at least 1.
            seed: Seed of the generator every `sample` call draws from.

        Raises:
            ValueError: If `min_matches` is below 1.
        """
        if min_matches < 1:
            raise ValueError('A context needs at least one matching train prefix')
        train = task.train
        self._min_matches = min_matches
        self._rng = np.random.default_rng(seed)
        self._vocabulary = task.vocabulary
        self._pool = suffix_pool.SuffixPool(train)
        # The activity codes of every train case. No train event is coded `UNK`, which the
        # vocabulary keeps out of the train split.
        self._case_codes = {
            case.case_id: self._vocabulary.encode(case.activities) for case in train.cases
        }
        # The train prefixes matching each tail of activity codes seen so far, in pool order, kept
        # across batches. Every train prefix matches the empty tail.
        self._tail_matches: dict[tuple[int, ...], np.ndarray] = {(): np.arange(len(self._pool))}
        # The tails whose one activity longer tails are in `_tail_matches`.
        self._expanded: set[tuple[int, ...]] = set()

    def sample(
        self, prefixes: Sequence[case_lib.Prefix], num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample `num_samples` suffixes per prefix, independently and with replacement, among
        the train prefixes matching its longest usable context.

        Args:
            prefixes: a batch of prefixes to forecast
            num_samples: The number of suffixes to sample per prefix.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in batch order.
        """
        # An activity unseen in train is coded `UNK`, which no train event holds.
        matches = [
            self._matches(tuple(self._vocabulary.encode(prefix.activities).tolist()))
            for prefix in prefixes
        ]
        # [n] How many train prefixes match each prefix
        sizes = np.array([len(matched) for matched in matches])
        # [n, K] Position of each sample's train prefix among its prefix's matches
        draws = self._rng.integers(0, sizes[:, None], size=(len(prefixes), num_samples))
        chosen = np.stack([matched[draw] for matched, draw in zip(matches, draws, strict=True)])
        return self._pool.forecasts(
            prefix_refs=[log_lib.PrefixRef.of(prefix) for prefix in prefixes], chosen=chosen
        )

    def _matches(self, context: tuple[int, ...]) -> np.ndarray:
        """The train prefixes ending in the longest tail of `context` that enough of them share.

        The train prefixes matching the last `k` activities shrink as `k` grows, so growing `k`
        from zero and stopping before too few remain finds the same tail as shrinking it from the
        whole context.

        Args:
            context: `[n]` the activity codes of the forecast prefix.

        Returns:
            np.ndarray: `[M]` int64 pool index of each matching train prefix, in pool order, at
            least `min_matches` of them unless every train prefix matches.
        """
        tail: tuple[int, ...] = ()
        for code in reversed(context):
            if tail not in self._expanded:
                self._expand(tail)
            longer = (code, *tail)
            if len(self._tail_matches.get(longer, ())) < self._min_matches:
                break
            tail = longer
        return self._tail_matches[tail]

    def _expand(self, tail: tuple[int, ...]) -> None:
        """Find the train prefixes matching each tail one activity longer than `tail`, among those
        matching `tail`.

        Args:
            tail: A tail whose matches are in `_tail_matches`.
        """
        matched = self._tail_matches[tail]
        k = len(tail) + 1
        prefix_refs = [self._pool.prefix_refs[index] for index in matched.tolist()]
        # The `k`-th last activity of each matching train prefix, -1 for one too short to hold it.
        kth_last = np.fromiter(
            (
                self._case_codes[prefix_ref.case_id][prefix_ref.length - k]
                if prefix_ref.length >= k
                else -1
                for prefix_ref in prefix_refs
            ),
            np.int64,
            len(prefix_refs),
        )
        for code in np.unique(kth_last[kth_last >= 0]).tolist():
            self._tail_matches[(code, *tail)] = matched[kth_last == code]
        self._expanded.add(tail)
