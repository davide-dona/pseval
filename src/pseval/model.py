from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from pseval import data


@runtime_checkable
class SuffixModel(Protocol):
    """A model that can sample suffixes for a batch of observed prefixes."""

    def sample(
        self, prefixes: data.PrefixBatch, num_samples: int, *, seed: int
    ) -> list[data.Forecast]:
        """Sample suffixes for a batch of observed prefixes.

        Args:
            prefixes: The observed prefixes.
            num_samples: Samples per prefix.
            seed: Seed of the batch's samples.

        Returns:
            list[data.Forecast]: Forecast `i` answers `prefixes.prefixes[i]`,
            with `num_samples` suffixes.
        """
        ...


def _batch_seed(seed: int, batch: int) -> int:
    """The seed handed to `sample` for one batch, derived from the run's seed.

    `sample` is stateless, so every call needs its own seed: reusing the run's seed would give
    every batch the same random stream. Hashing the pair keeps batch streams independent within a
    run and across runs, where `seed + batch` would let neighboring run seeds share batches.

    Args:
        seed: The run's seed.
        batch: The batch index.

    Returns:
        int: A 32-bit seed, usable by numpy, torch, or jax.
    """
    return int(np.random.SeedSequence((seed, batch)).generate_state(1)[0])


def forecast_batches(
    model: SuffixModel,
    log: data.Log,
    prefixes: Sequence[data.Prefix],
    num_samples: int,
    *,
    max_suffix_length: int,
    seed: int,
    batch_size: int,
) -> Iterator[list[data.Forecast]]:
    """Sample a model's forecasts for prefixes of a log, one batch at a time.

    The prefixes are sorted by length and cut into batches of `batch_size`.
    Every batch is checked before it is yielded.

    Args:
        model: The model to sample.
        log: The split the prefixes were taken from.
        prefixes: The prefixes to forecast.
        num_samples: Samples per prefix, at least two.
        max_suffix_length: The most events a sample may hold.
        seed: Seed every batch seed is derived from.
        batch_size: Prefixes per `sample` call.

    Yields:
        list[data.Forecast]: Each batch's forecasts, in batch order.

    Raises:
        ValueError: On `num_samples` below two, a forecast count or order other than the batch's
            prefixes, a wrong sample count, a sample longer than `max_suffix_length`, or a
            negative or non-finite time.
    """
    # Every metric compares samples with each other, so it needs at least two.
    if num_samples < 2:
        raise ValueError('Every metric needs at least two samples per prefix')
    ordered = sorted(prefixes, key=lambda prefix: prefix.length)
    for batch, start in enumerate(range(0, len(ordered), batch_size)):
        batch_prefixes = ordered[start : start + batch_size]
        forecasts = model.sample(
            log.batch(batch_prefixes), num_samples, seed=_batch_seed(seed=seed, batch=batch)
        )
        # Check that the model answered each prefix
        if len(forecasts) != len(batch_prefixes):
            raise ValueError(f'{len(forecasts)} forecasts answer {len(batch_prefixes)} prefixes')
        # Check that each forecast answers is well-formed
        for prefix, forecast in zip(batch_prefixes, forecasts, strict=True):
            _check_forecast(
                prefix=prefix,
                forecast=forecast,
                num_samples=num_samples,
                max_suffix_length=max_suffix_length,
            )
        yield forecasts


def _check_forecast(
    prefix: data.Prefix, forecast: data.Forecast, *, num_samples: int, max_suffix_length: int
) -> None:
    """Check that one forecast answers `prefix` with well-formed samples.

    Args:
        prefix: The prefix the model was asked about.
        forecast: The forecast it returned.
        num_samples: How many samples the prefix was asked for.
        max_suffix_length: The most events a sample may hold.

    Raises:
        ValueError: If the forecast answers another prefix, holds another sample count, holds a
            sample longer than `max_suffix_length`, or holds a negative or non-finite time.
    """
    if forecast.prefix != prefix:
        raise ValueError(f'The forecast of {prefix} answers {forecast.prefix}')
    if len(forecast) != num_samples:
        raise ValueError(f'{prefix} has {len(forecast)} samples instead of {num_samples}')
    if forecast.lengths.max() > max_suffix_length:
        raise ValueError(f'{prefix} has a sample longer than the cap of {max_suffix_length}')
    minutes = np.concatenate([np.zeros(0), *(sample.inter_event_minutes for sample in forecast)])
    if not np.isfinite(minutes).all() or (minutes < 0).any():
        raise ValueError(f'{prefix} has a negative or non-finite sample time')
