from collections.abc import Sequence

import numpy as np
import torch

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _scoring_rules as scoring_rules


class SuffixLengthMetrics(metrics_base.FamilyMetrics):
    """Scores the sampled suffix lengths: their fair CRPS, its spread term, the randomized PIT of
    the observed length among them, and the fraction of samples the model closed at the length
    cap."""

    family = metrics_base.Family.SUFFIX_LENGTH
    metrics = (
        metrics_base.Metric(name='suffix_length_crps', proper=True),
        metrics_base.Metric(name='suffix_length_crps_spread'),
        metrics_base.Metric(name='suffix_length_truth_quantile'),
        metrics_base.Metric(name='truncated_sample_rate'),
    )

    def compute(
        self, pairings: Sequence[pairing_lib.Pairing], *, device: torch.device
    ) -> dict[str, np.ndarray]:
        del device  # Nothing here is solved on a device.
        crps, spread, quantile = [], [], []
        for pairing in pairings:
            lengths = pairing.forecast.lengths.astype(np.float64)
            observed = float(len(pairing.observed))
            crps.append(scoring_rules.crps(lengths, observed))
            spread.append(scoring_rules.crps_spread(lengths))
            quantile.append(
                scoring_rules.randomized_pit(
                    lengths, observed, noise=scoring_rules.pit_noise(pairing.prefix_ref)
                )
            )
        return {
            'suffix_length_crps': np.array(crps),
            'suffix_length_crps_spread': np.array(spread),
            'suffix_length_truth_quantile': np.array(quantile),
            'truncated_sample_rate': np.array(
                [pairing.forecast.truncated.mean() for pairing in pairings], dtype=np.float64
            ),
        }
