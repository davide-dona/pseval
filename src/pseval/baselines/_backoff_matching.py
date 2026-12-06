import numpy as np

from pseval._benchmark import benchmark as benchmark_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._model import protocol
from pseval.baselines import _suffix_pool as suffix_pool


class BackoffMatching(protocol.SuffixModel):
    """The backoff matching baseline, which samples the suffixes of the train prefixes ending in
    the longest run of the forecast prefix's last activities that enough of them share.

    A train prefix matches the last `k` activities of a prefix when its own last `k` activities
    are the same. The baseline tries `k` from the whole prefix down to zero and keeps the first
    `k` that at least `min_matches` train prefixes match; at zero every train prefix matches, as
    in `Unconditional`.
    """

    def __init__(self, benchmark: benchmark_lib.Benchmark, *, min_matches: int, seed: int) -> None:
        """Collect the suffix of every train prefix and the activities leading to it
        in the train split of the benchmark.

        Args:
            benchmark: The benchmark whose train split the baseline copies.
            min_matches: The fewest train prefixes a context must match to be used, at least 1.
            seed: Seed of the generator every `sample` call draws from.

        Raises:
            ValueError: If `min_matches` is below 1.
        """
        if min_matches < 1:
            raise ValueError('A context needs at least one matching train prefix')
        train = benchmark.train
        self._min_matches = min_matches
        self._rng = np.random.default_rng(seed)
        self._vocabulary = benchmark.vocabulary
        self._pool = suffix_pool.SuffixPool(train)
        # [events] The activity code of every train event, never `UNK`, which the vocabulary
        # keeps out of the train split.
        self._codes = self._vocabulary.encode(self._pool.activities)
        case_offsets = train.case_offsets()
        case = np.searchsorted(case_offsets, self._pool.starts, side='right') - 1
        # [N] How many events each train prefix holds
        self._prefix_lengths = self._pool.starts - case_offsets[case]
        # The matching train prefixes of each context seen so far, kept across batches.
        self._context_matches: dict[tuple[int, ...], np.ndarray] = {}

    def sample(
        self, prefixes: log_lib.PrefixBatch, num_samples: int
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
        codes = self._vocabulary.encode(prefixes.events['activity'].to_numpy())
        matches = []
        for prefix_codes in np.split(codes, prefixes.prefix_offsets[1:-1]):
            context = tuple(prefix_codes.tolist())
            if context not in self._context_matches:
                self._context_matches[context] = self._matches(context)
            matches.append(self._context_matches[context])
        # [n] How many train prefixes match each prefix
        sizes = np.array([len(matched) for matched in matches])
        # [n, K] Position of each sample's train prefix among its prefix's matches
        draws = self._rng.integers(0, sizes[:, None], size=(len(prefixes), num_samples))
        chosen = np.stack([matched[draw] for matched, draw in zip(matches, draws, strict=True)])
        return self._pool.forecasts(prefix_refs=prefixes.prefix_refs, chosen=chosen)

    def _matches(self, context: tuple[int, ...]) -> np.ndarray:
        """The train prefixes ending in the longest tail of `context` that enough of them share.

        The train prefixes matching the last `k` activities shrink as `k` grows, so growing `k`
        from zero and stopping before too few remain finds the same tail as shrinking it from the
        whole context.

        Args:
            context: `[n]` the activity codes of the forecast prefix.

        Returns:
            np.ndarray: `[M]` int64 index of each matching train prefix, at least `min_matches`
            of them unless every train prefix matches.
        """
        matched = np.arange(len(self._pool))
        for k, code in enumerate(reversed(context), start=1):
            long_enough = matched[self._prefix_lengths[matched] >= k]
            kept = long_enough[self._codes[self._pool.starts[long_enough] - k] == code]
            if len(kept) < self._min_matches:
                break
            matched = kept
        return matched
