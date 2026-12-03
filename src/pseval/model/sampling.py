from collections.abc import Iterator, Sequence

import numpy as np

from pseval import log as log_lib
from pseval.model import forecast as forecast_lib
from pseval.model import protocol


def forecast_batches(
    model: protocol.SuffixModel,
    log: log_lib.Log,
    prefixes: Sequence[log_lib.Prefix],
    num_samples: int,
    *,
    max_suffix_length: int,
    batch_size: int,
) -> Iterator[list[forecast_lib.Forecast]]:
    """Sample a model's forecasts for prefixes of a log, one batch at a time.

    The prefixes are sorted by length and cut into batches of `batch_size`.
    Every batch is checked before it is yielded.

    Args:
        model: The model to sample.
        log: The split the prefixes were taken from.
        prefixes: The prefixes to forecast.
        num_samples: Samples per prefix, at least two.
        max_suffix_length: The most events a sample may hold.
        batch_size: Prefixes per `sample` call.

    Yields:
        list[forecast_lib.Forecast]: Each batch's forecasts, in batch order.

    Raises:
        ValueError: On `num_samples` below two, a forecast count or order other than the batch's
            prefixes, a wrong sample count, a sample longer than `max_suffix_length`, or a
            negative or non-finite time.
    """
    # Every metric compares samples with each other, so it needs at least two.
    if num_samples < 2:
        raise ValueError('Every metric needs at least two samples per prefix')
    # Sort the prefixes by length so that the model can batch them efficiently.
    ordered = sorted(prefixes, key=lambda prefix: prefix.length)
    for start in range(0, len(ordered), batch_size):
        batch_prefixes = ordered[start : start + batch_size]
        # Sample the batch
        forecasts = model.sample(log.batch(batch_prefixes), num_samples)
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
    prefix: log_lib.Prefix,
    forecast: forecast_lib.Forecast,
    *,
    num_samples: int,
    max_suffix_length: int,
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
    minutes = forecast.inter_event_minutes
    if not np.isfinite(minutes).all() or (minutes < 0).any():
        raise ValueError(f'{prefix} has a negative or non-finite sample time')
