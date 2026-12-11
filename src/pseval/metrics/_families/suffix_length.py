from collections.abc import Sequence

import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pair as pair_lib
from pseval.metrics import _scoring_rules as scoring_rules


class SuffixLengthMetrics(metrics_base.FamilyMetrics):
    """Scores the sampled suffix lengths: their fair CRPS, its spread term, the randomized PIT of
    the observed length among them, and the fraction of samples the model closed at the length
    cap."""

    metrics = (
        metrics_base.Metric(name='suffix_length_crps', proper=True),
        metrics_base.Metric(name='suffix_length_crps_spread', proper=False),
        metrics_base.Metric(name='suffix_length_truth_quantile', proper=False),
        metrics_base.Metric(name='truncated_sample_rate', proper=False),
    )

    def values(self, pairs: Sequence[pair_lib.ForecastPair]) -> list[tuple[float, ...]]:
        return [
            (
                *scoring_rules.scalar_scores(
                    samples=pair.forecast.lengths.astype(np.float64),
                    observed=float(len(pair.observed)),
                    prefix_ref=pair.forecast.prefix_ref,
                ),
                float(pair.forecast.truncated.mean()),
            )
            for pair in pairs
        ]
