import numpy as np

from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics import _scoring_rules as scoring_rules


def _lengths(inputs: inputs_lib.MetricInputs) -> tuple[np.ndarray, float]:
    """`[K]` float64 length of each sample, and the length of the observed suffix."""
    suffix_lengths = inputs.pairing.lengths.astype(np.float64)  # [K + 1], observed last
    return suffix_lengths[:-1], float(suffix_lengths[-1])


class SuffixLengthCrps(metrics_base.Metric):
    """The fair CRPS of the sampled suffix lengths."""

    name = 'suffix_length_crps'
    family = metrics_base.Family.SUFFIX_LENGTH
    proper = True

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        lengths, observed_length = _lengths(inputs)
        return scoring_rules.crps(lengths, observed_length)


class SuffixLengthCrpsSpread(metrics_base.Metric):
    """The spread term of the suffix length CRPS."""

    name = 'suffix_length_crps_spread'
    family = metrics_base.Family.SUFFIX_LENGTH

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        lengths, _ = _lengths(inputs)
        return scoring_rules.crps_spread(lengths)


class SuffixLengthTruthQuantile(metrics_base.Metric):
    """The randomized PIT of the observed suffix length among the sampled lengths."""

    name = 'suffix_length_truth_quantile'
    family = metrics_base.Family.SUFFIX_LENGTH

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        lengths, observed_length = _lengths(inputs)
        return scoring_rules.randomized_pit(lengths, observed_length, noise=inputs.pit_noise)


class TruncatedSampleRate(metrics_base.Metric):
    """The fraction of samples the model closed at the length cap."""

    name = 'truncated_sample_rate'
    family = metrics_base.Family.SUFFIX_LENGTH

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        return float(inputs.pairing.truncated.mean())
