from collections.abc import Sequence

import torch

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._task.fitted import vocabulary as vocabulary_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic._metrics.kernels import suffix as suffix_kernel
from suffixeval.probabilistic._metrics.scoring_rules import kernel as kernel_rules

# The metrics of the activity group, in column order.
NAMES = ('activity/kernel_score', 'activity/kernel_spread')


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[forecast_lib.Forecast]],
    *,
    vocabulary: vocabulary_lib.Vocabulary,
    device: torch.device,
) -> list[dict[str, float]]:
    """Return the fair signature kernel score of each prefix's samples over their activities
    alone, and the score's spread term.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        vocabulary: The task's vocabulary, one signature path axis per entry.
        device: The device the kernels are solved on.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    return [
        dict(
            zip(
                NAMES,
                (kernel_rules.kernel_score(matrix), kernel_rules.kernel_spread(matrix)),
                strict=True,
            )
        )
        for matrix in suffix_kernel.activity_kernel_matrices(
            scored_prefixes=scored_prefixes, vocabulary=vocabulary, device=device
        )
    ]
