import dataclasses
from collections.abc import Callable

from pseval.metrics import inputs as inputs_lib


@dataclasses.dataclass(frozen=True)
class Metric:
    """One column of the scores file.

    Attributes:
        name: The column name.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
    """

    name: str
    proper: bool = False


@dataclasses.dataclass(frozen=True)
class MetricFamily:
    """Metrics computed together by one definition function.

    Attributes:
        name: The family name, the module of `pseval.metrics.definitions` that defines it.
        metrics: The family's metrics, in scores file column order.
        compute: Maps one prefix's inputs to the value of every metric, in `metrics` order.
    """

    name: str
    metrics: tuple[Metric, ...]
    compute: Callable[[inputs_lib.MetricInputs], tuple[float, ...]]

    def values(self, inputs: inputs_lib.MetricInputs) -> list[float]:
        """Compute the family's metrics for one prefix.

        Args:
            inputs: The prefix's metric inputs.

        Returns:
            list[float]: One value per metric, in `metrics` order.

        Raises:
            ValueError: If `compute` returns another number of values than `metrics` holds.
        """
        values = self.compute(inputs)
        if len(values) != len(self.metrics):
            raise ValueError(
                f'The {self.name} family computes {len(values)} values, not {len(self.metrics)}'
            )
        return [float(value) for value in values]
