from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from pseval import artifact
from pseval.benchmark import calibration as calibration_lib
from pseval.log import log as log_lib
from pseval.metrics import base as metrics_base
from pseval.metrics import inputs as inputs_lib
from pseval.model import forecast as forecast_lib


def score_batch(
    calibration: calibration_lib.Calibration,
    log: log_lib.Log,
    forecasts: Sequence[forecast_lib.Forecast],
    *,
    device: torch.device,
) -> pd.DataFrame:
    """Score a batch of forecasts against the observed suffixes of their prefixes.

    The forecasts must have passed the checks of `pseval.model.sampling.forecast_batches` when
    they were sampled. Activities outside the vocabulary, unseen in train, are scored as `UNK`,
    whether a prefix, an observed suffix, or a sample holds them.

    Args:
        calibration: The benchmark's calibration, fitted on train.
        log: The split the prefixes were taken from.
        forecasts: The forecasts to score.
        device: The device the signature kernels are solved on.

    Returns:
        pd.DataFrame: One scores row per forecast in input order: the `artifact.PREFIX_FIELDS`
        columns, the int64 `suffix_length` of the observed suffix, then one float64 column per
        metric, in `metrics_base.metric_names()` order.
    """
    pairings = [
        _pairing(calibration=calibration, log=log, forecast=forecast) for forecast in forecasts
    ]
    batch = inputs_lib.MetricInputs.of_batch(
        pairings,
        declare_checker=calibration.declare_checker,
        embedding=calibration.embedding,
        alphabet=calibration.vocabulary.names,
        device=device,
    )
    keys = pd.DataFrame(
        artifact.encode_prefix_refs([pairing.prefix_ref for pairing in pairings])
        | {
            'suffix_length': np.fromiter(
                (pairing.lengths[-1] for pairing in pairings), np.int64, len(pairings)
            )
        }
    )
    metrics = pd.DataFrame(
        [metrics_base.compute(inputs) for inputs in batch],
        columns=metrics_base.metric_names(),
        dtype=np.float64,
    )
    return pd.concat([keys, metrics], axis=1)


def _pairing(
    calibration: calibration_lib.Calibration,
    log: log_lib.Log,
    forecast: forecast_lib.Forecast,
) -> inputs_lib.Pairing:
    """Join one forecast with its prefix and observed suffix from `log`, all in codes."""
    prefix_activities = log.prefix_activities(forecast.prefix_ref)
    observed = log.suffix_activities(forecast.prefix_ref)
    # One lookup codes the prefix, the samples, and the observed suffix, in that order.
    codes = calibration.vocabulary.encode(
        np.concatenate([prefix_activities, forecast.activities, observed])
    )
    return inputs_lib.Pairing(
        prefix_ref=forecast.prefix_ref,
        prefix_codes=codes[: len(prefix_activities)],
        codes=codes[len(prefix_activities) :],
        inter_event_minutes=np.concatenate(
            [
                forecast.inter_event_minutes,
                log.suffix_inter_event_minutes(forecast.prefix_ref),
            ]
        ),
        offsets=np.append(forecast.offsets, forecast.offsets[-1] + len(observed)),
        truncated=forecast.truncated,
    )
