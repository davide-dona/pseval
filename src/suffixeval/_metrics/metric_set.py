from collections.abc import Sequence
from typing import Protocol

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._model import answers as answers_lib


class MetricSet[A: answers_lib.Answer](Protocol):
    """Every metric of one setting, with the state fitted on train they read."""

    @property
    def names(self) -> tuple[str, ...]:
        """The name of each metric, `group/metric`, in the column order of the scores file."""
        ...

    def compute(
        self, scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[A]]
    ) -> list[dict[str, float]]:
        """Compute every metric for a batch of scored prefixes.

        Args:
            scored_prefixes: The scored prefixes, at least one.

        Returns:
            list[dict[str, float]]: The value of each metric on each prefix, by name, in `names`
            order, prefixes in input order.
        """
        ...
