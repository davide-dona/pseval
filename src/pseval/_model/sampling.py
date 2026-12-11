from collections.abc import Iterator, Sequence

import numpy as np

from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval._model import protocol


def forecast_batches(
    model: protocol.SuffixModel,
    log: log_lib.Log,
    prefix_refs: Sequence[log_lib.PrefixRef],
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
        log: The split the prefixes are taken from.
        prefix_refs: The prefixes to forecast, scored prefixes of `log`.
        num_samples: Samples per prefix, at least two.
        max_suffix_length: The most events a sample may hold.
        batch_size: Prefixes per `sample` call.

    Yields:
        list[forecast_lib.Forecast]: Each batch's forecasts, in batch order.

    Raises:
        ValueError: On `num_samples` below two, a forecast count or order other than the batch's
            prefixes, a wrong sample count, a sample longer than `max_suffix_length`, or a sample
            whose inter-event times are not one finite, non-negative time per activity.
    """
    # Every metric compares samples with each other, so it needs at least two.
    if num_samples < 2:
        raise ValueError('Every metric needs at least two samples per prefix')

    # Sort the prefixes by length so that the model can batch them efficiently.
    ordered = sorted(prefix_refs, key=lambda prefix_ref: prefix_ref.length)

    for start in range(0, len(ordered), batch_size):
        batch_refs = ordered[start : start + batch_size]
        # Build the prefixes from the log
        prefixes = [log.prefix(prefix_ref) for prefix_ref in batch_refs]
        # Sample the batch
        forecasts = model.sample(prefixes, num_samples)
        # Check that the model answered each prefix
        if len(forecasts) != len(prefixes):
            raise ValueError(f'{len(forecasts)} forecasts answer {len(prefixes)} prefixes')
        # Check that each forecast is well-formed
        for prefix_ref, forecast in zip(batch_refs, forecasts, strict=True):
            _check_forecast(
                prefix_ref=prefix_ref,
                forecast=forecast,
                num_samples=num_samples,
                max_suffix_length=max_suffix_length,
            )
        yield forecasts


def _check_forecast(
    prefix_ref: log_lib.PrefixRef,
    forecast: forecast_lib.Forecast,
    *,
    num_samples: int,
    max_suffix_length: int,
) -> None:
    """Check that one forecast answers `prefix_ref` as requested.

    Args:
        prefix_ref: The prefix the model was asked about.
        forecast: The forecast it returned.
        num_samples: How many samples the prefix was asked for.
        max_suffix_length: The most events a sample may hold.

    Raises:
        ValueError: If the forecast answers another prefix, holds another sample count, or holds
            a sample longer than `max_suffix_length` or whose inter-event times are not one
            finite, non-negative time per activity.
    """
    if forecast.prefix_ref != prefix_ref:
        raise ValueError(f'The forecast of {prefix_ref} answers {forecast.prefix_ref}')
    if len(forecast) != num_samples:
        raise ValueError(f'{prefix_ref} has {len(forecast)} samples instead of {num_samples}')
    if forecast.lengths.max() > max_suffix_length:
        raise ValueError(f'{prefix_ref} has a sample longer than the cap of {max_suffix_length}')
    for suffix in forecast:
        minutes = suffix.inter_event_minutes
        if suffix.activities.ndim != 1 or minutes.shape != suffix.activities.shape:
            raise ValueError(f'{prefix_ref} has a sample without one time per activity')
        if not np.isfinite(minutes).all() or (minutes < 0).any():
            raise ValueError(f'{prefix_ref} has a negative or non-finite inter-event time')
