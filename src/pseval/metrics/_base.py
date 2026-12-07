import enum
from collections.abc import Collection
from typing import Any, ClassVar

from pseval.metrics import _inputs as inputs_lib


class Family(enum.StrEnum):
    """A group of related metrics, such as those scoring one quantity."""

    JOINT = 'joint'
    """The activities and times of the suffix together."""
    ACTIVITY = 'activity'
    """The order of the suffix's activities, ignoring time."""
    SUFFIX_LENGTH = 'suffix_length'
    """The number of events left in the case."""
    REMAINING_TIME = 'remaining_time'
    """The time left until the case's last event."""
    CONFORMANCE = 'conformance'
    """Whether the completed case satisfies the Declare model mined on train."""


# Every metric, by name, in definition order. Defining a `Metric` subclass with a name adds it.
REGISTRY: dict[str, type['Metric']] = {}


class Metric:
    """One column of the scores file, computed from one prefix's inputs.

    Attributes:
        name: The column name.
        family: The family the metric is grouped in.
        proper: Whether the metric is a fair proper scoring rule, lower is better, that models are
            ranked on. Every other metric is a diagnostic and never ranks.
    """

    name: ClassVar[str]
    family: ClassVar[Family]
    proper: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register a subclass that names its column.

        Raises:
            ValueError: If another metric already has the subclass's name.
        """
        super().__init_subclass__(**kwargs)
        if 'name' not in cls.__dict__:
            return
        if cls.name in REGISTRY:
            raise ValueError(f'Two metrics are named {cls.name}')
        REGISTRY[cls.name] = cls

    @staticmethod
    def compute(inputs: inputs_lib.MetricInputs) -> float:
        """Compute the metric for one prefix.

        Args:
            inputs: The prefix's metric inputs.

        Returns:
            float: The metric's value.
        """
        raise NotImplementedError


def select(
    *,
    families: Collection[Family] | None = None,
    names: Collection[str] | None = None,
    proper: bool | None = None,
) -> list[type[Metric]]:
    """Select the registered metrics that pass every given filter.

    Args:
        families: Keep only metrics of these families. `None` keeps every family.
        names: Keep only metrics with these names. `None` keeps every name.
        proper: Keep only proper metrics if true, only diagnostics if false. `None` keeps both.

    Returns:
        list[type[Metric]]: The selected metrics in scores file column order, the order they are
        registered in.
    """
    return [
        metric
        for metric in REGISTRY.values()
        if (families is None or metric.family in families)
        and (names is None or metric.name in names)
        and (proper is None or metric.proper == proper)
    ]


def metric_names(
    *, families: Collection[Family] | None = None, proper: bool | None = None
) -> list[str]:
    """Name the registered metrics that pass every given filter.

    Args:
        families: Keep only metrics of these families. `None` keeps every family.
        proper: Keep only proper metrics if true, only diagnostics if false. `None` keeps both.

    Returns:
        list[str]: The selected metric names, the scores file columns, in column order.
    """
    return [metric.name for metric in select(families=families, proper=proper)]


def compute(
    inputs: inputs_lib.MetricInputs,
    *,
    families: Collection[Family] | None = None,
    names: Collection[str] | None = None,
) -> dict[str, float]:
    """Compute the selected metrics for one prefix.

    Args:
        inputs: The prefix's metric inputs.
        families: Compute only metrics of these families. `None` computes every family.
        names: Compute only metrics with these names. `None` computes every name.

    Returns:
        dict[str, float]: The value of each selected metric by name, in scores file column order.
    """
    return {
        metric.name: float(metric.compute(inputs))
        for metric in select(families=families, names=names)
    }
