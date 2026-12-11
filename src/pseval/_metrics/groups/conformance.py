from collections.abc import Sequence

import numpy as np

from pseval._metrics import scored_prefix as scored_prefix_lib
from pseval._task.fitted import declare as declare_lib

# The metrics of the conformance group, in column order.
NAMES = ('conformance/sample_rate',)


def values(
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix],
    *,
    declare: declare_lib.DeclareModel,
) -> list[dict[str, float]]:
    """Return the fraction of each prefix's samples whose completed trace satisfies the Declare
    model.

    Traces are checked by activity name, since an activity the model does not mention matches no
    constraint whatever its name.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        declare: The Declare model mined on train.

    Returns:
        list[dict[str, float]]: The value of each of `NAMES` on each prefix, in input order.
    """
    # Every sample of every prefix, completing its prefix, in one batched check.
    full = declare.checker.check(
        [
            np.concatenate([scored_prefix.prefix_activities, sample.activities])
            for scored_prefix in scored_prefixes
            for sample in scored_prefix.forecast
        ]
    ).full
    samples_per_prefix = [len(scored_prefix.forecast) for scored_prefix in scored_prefixes]
    per_prefix = np.split(np.asarray(full, dtype=bool), np.cumsum(samples_per_prefix)[:-1])
    return [dict(zip(NAMES, (float(checks.mean()),), strict=True)) for checks in per_prefix]
