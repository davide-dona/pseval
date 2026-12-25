from collections.abc import Sequence

import numpy as np

from suffixeval._metrics import scored_prefix as scored_prefix_lib
from suffixeval._model import answers as answers_lib
from suffixeval._task.fitted import declare as declare_lib


def completed_case_conformance[A: answers_lib.Answer](
    scored_prefixes: Sequence[scored_prefix_lib.ScoredPrefix[A]],
    *,
    declare: declare_lib.DeclareModel,
) -> list[np.ndarray]:
    """Check whether each case a model completes satisfies the Declare model.

    Cases are checked by activity name, since an activity the model does not mention matches no
    constraint whatever its name.

    Args:
        scored_prefixes: The scored prefixes, at least one.
        declare: The Declare model mined on train.

    Returns:
        list[np.ndarray]: For each prefix in input order, `[K]` bool, whether the prefix followed
        by each of the answer's `K` suffixes satisfies every constraint.
    """
    # Every suffix of every prefix, completing its prefix, in one batched check.
    full = declare.checker.check(
        [
            np.concatenate([scored_prefix.prefix_activities, suffix.activities])
            for scored_prefix in scored_prefixes
            for suffix in scored_prefix.answer.suffixes
        ]
    ).full
    suffixes_per_prefix = [len(scored_prefix.answer.suffixes) for scored_prefix in scored_prefixes]
    return np.split(np.asarray(full, dtype=bool), np.cumsum(suffixes_per_prefix)[:-1])
