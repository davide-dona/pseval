import dataclasses
from collections.abc import Callable
from typing import NewType

from pseval.metrics import inputs as inputs_lib

# The name of a metric, its column in the scores file.
MetricName = NewType('MetricName', str)


@dataclasses.dataclass(frozen=True)
class Metric:
    """One column of the scores file.

    Attributes:
        name: The column name.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
    """

    name: MetricName
    proper: bool = False


@dataclasses.dataclass(frozen=True)
class MetricFamily:
    """Metrics computed together by one definition function.

    Attributes:
        name: The family name, the module of `pseval.metrics.definitions` that defines it.
        metrics: The family's metrics, in scores file column order.
        compute: Maps one prefix's inputs to the value of every metric, by metric name.
    """

    name: str
    metrics: tuple[Metric, ...]
    compute: Callable[[inputs_lib.MetricInputs], dict[str, float]]

    def values(self, inputs: inputs_lib.MetricInputs) -> list[float]:
        """Compute the family's metrics for one prefix.

        Args:
            inputs: The prefix's metric inputs.

        Returns:
            list[float]: One value per metric, in `metrics` order.

        Raises:
            KeyError: If `compute` names other values than `metrics`.
        """
        values = self.compute(inputs)
        names = [metric.name for metric in self.metrics]
        if set(values) != set(names):
            raise KeyError(f'The {self.name} family computes {sorted(values)}, not {names}')
        return [float(values[name]) for name in names]
