import dataclasses

from pseval._log import log as log_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """Every metric of a model's samples for one prefix.

    Attributes:
        prefix_ref: The prefix the scored samples continue.
        values: The value of each metric, by metric name, in `pseval.metrics.metric_names()`
            order.
    """

    prefix_ref: log_lib.PrefixRef
    values: dict[str, float]
