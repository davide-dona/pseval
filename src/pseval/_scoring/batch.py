from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from pseval import _artifact as artifact
from pseval._benchmark.components import declare as declare_lib
from pseval._benchmark.components import time_scale as time_scale_lib
from pseval._benchmark.components import vocabulary as vocabulary_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics._signature import embedding as embedding_lib


def score_batch(
    vocabulary: vocabulary_lib.Vocabulary,
    declare: declare_lib.DeclareModel,
    time_scale: time_scale_lib.TimeScale,
    log: log_lib.Log,
    forecasts: Sequence[forecast_lib.Forecast],
    *,
    device: torch.device,
) -> pd.DataFrame:
    """Score a batch of forecasts against the observed suffixes of their prefixes.

    The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
    were sampled. Activities outside the vocabulary, unseen in train, are scored as `UNK`,
    whether a prefix, an observed suffix, or a sample holds them.

    Args:
        vocabulary: The benchmark's vocabulary, which codes every activity.
        declare: The benchmark's Declare model, which full conformance checks.
        time_scale: The benchmark's time scale of the path embedding.
        log: The split the prefixes were taken from.
        forecasts: The forecasts to score.
        device: The device the signature kernels are solved on.

    Returns:
        pd.DataFrame: One scores row per forecast in input order: the `artifact.PREFIX_FIELDS`
        columns, the int64 `suffix_length` of the observed suffix, then one float64 column per
        metric, in `metrics_base.metric_names()` order.
    """
    pairings = [
        _pairing(vocabulary=vocabulary, log=log, forecast=forecast) for forecast in forecasts
    ]
    batch = inputs_lib.MetricInputs.of_batch(
        pairings,
        declare_checker=declare.checker,
        # One activity axis per vocabulary entry.
        embedding=embedding_lib.PathEmbedding(
            time_scale=time_scale.value, alphabet=len(vocabulary.names)
        ),
        alphabet=vocabulary.names,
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
    vocabulary: vocabulary_lib.Vocabulary,
    log: log_lib.Log,
    forecast: forecast_lib.Forecast,
) -> inputs_lib.Pairing:
    """Join one forecast with its prefix and observed suffix from `log`, all in codes."""
    prefix_activities = log.prefix_activities(forecast.prefix_ref)
    observed = log.suffix_activities(forecast.prefix_ref)
    # One lookup codes the prefix, the samples, and the observed suffix, in that order.
    codes = vocabulary.encode(np.concatenate([prefix_activities, forecast.activities, observed]))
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
