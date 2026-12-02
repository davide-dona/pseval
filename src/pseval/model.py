from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from pseval import contract as contract_lib
from pseval import data


@runtime_checkable
class SuffixModel(Protocol):
    """What pseval asks of a trained model."""

    def sample(
        self, prefixes: data.PrefixBatch, num_samples: int, *, seed: int
    ) -> list[data.Forecast]:
        """Sample suffixes for a batch of observed prefixes.

        The samples must depend on nothing but `prefixes` and `seed`.

        Args:
            prefixes: The observed prefixes, holding no event past each prefix's last.
            num_samples: Samples per prefix.
            seed: Seed of the batch's samples.

        Returns:
            list[data.Forecast]: Forecast `i` answers `prefixes.prefixes[i]` and holds
            `num_samples` samples named from the benchmark vocabulary, in inter-event minutes, each
            at most the benchmark's `max_suffix_length` events long.
        """
        ...


def batch_seed(seed: int, batch: int) -> int:
    """The seed handed to `sample` for one batch, independent across batches."""
    return int(np.random.SeedSequence((seed, batch)).generate_state(1)[0])


def forecast_batches(
    model: SuffixModel,
    log: data.Log,
    prefixes: Sequence[data.Prefix],
    num_samples: int,
    *,
    contract: contract_lib.Contract,
    seed: int,
    batch_size: int,
) -> Iterator[list[data.Forecast]]:
    """Sample a model's forecasts for prefixes of a log, one batch at a time.

    The prefixes are sorted by length and cut into batches of `batch_size`, batch `b` seeded by
    `batch_seed(seed, b)`, so equal arguments always give equal batches. Every batch is checked
    against the contract before it is yielded.

    Args:
        model: The model to sample.
        log: The split the prefixes were taken from.
        prefixes: The prefixes to forecast.
        num_samples: Samples per prefix.
        contract: The contract every forecast must honor.
        seed: Seed every batch seed is derived from.
        batch_size: Prefixes per `sample` call.

    Yields:
        list[data.Forecast]: Each batch's forecasts, in batch order.

    Raises:
        ValueError: If a batch breaks the contract.
    """
    ordered = sorted(prefixes, key=lambda prefix: prefix.length)
    for batch, start in enumerate(range(0, len(ordered), batch_size)):
        batch_prefixes = ordered[start : start + batch_size]
        forecasts = model.sample(
            log.batch(batch_prefixes), num_samples, seed=batch_seed(seed=seed, batch=batch)
        )
        contract.require_forecasts(
            prefixes=batch_prefixes, forecasts=forecasts, num_samples=num_samples
        )
        yield forecasts
