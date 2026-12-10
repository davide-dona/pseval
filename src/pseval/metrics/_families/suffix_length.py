import dataclasses
from collections.abc import Sequence

import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics import _scoring_rules as scoring_rules
from pseval.metrics._families import scalar_view


@dataclasses.dataclass(frozen=True, eq=False)
class LengthView(scalar_view.ScalarView):
    """The length of each sample of a prefix and of its observed suffix, in events.

    Attributes:
        truncated: `[K]` whether the model closed each sample at the length cap.
    """

    truncated: np.ndarray


class SuffixLengthMetrics(metrics_base.FamilyMetrics[LengthView]):
    """Scores the sampled suffix lengths: their fair CRPS, its spread term, the randomized PIT of
    the observed length among them, and the fraction of samples the model closed at the length
    cap."""

    family = metrics_base.Family.SUFFIX_LENGTH
    metrics = (
        metrics_base.Metric(name='suffix_length_crps', proper=True, compute=scalar_view.crps),
        metrics_base.Metric(
            name='suffix_length_crps_spread', proper=False, compute=scalar_view.crps_spread
        ),
        metrics_base.Metric(
            name='suffix_length_truth_quantile', proper=False, compute=scalar_view.truth_quantile
        ),
        metrics_base.Metric(
            name='truncated_sample_rate', proper=False, compute=lambda view: view.truncated.mean()
        ),
    )

    def views(self, pairings: Sequence[pairing_lib.Pairing]) -> list[LengthView]:
        return [
            LengthView(
                samples=pairing.forecast.lengths.astype(np.float64),
                observed=float(len(pairing.observed)),
                pit_noise=scoring_rules.pit_noise(pairing.prefix_ref),
                truncated=pairing.forecast.truncated,
            )
            for pairing in pairings
        ]
