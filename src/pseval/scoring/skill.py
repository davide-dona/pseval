from pseval import artifact
from pseval.metrics import catalog
from pseval.scoring import store as scoring_store
from pseval.scoring import summary as summary_lib


def skill(scores: scoring_store.Scores, reference: scoring_store.Scores) -> summary_lib.Summary:
    """Return the skill of every proper score against a reference, overall and by length.

    The skill is `1 - mean / reference mean`: zero for the reference, one for a perfect score,
    negative when worse than the reference. Ranking by skill equals ranking by the mean. Every
    proper score is a fair estimator, so the skill compares models sampled with any sample count.
    The reported reference is the unconditional one, from `pseval.published_reference` or
    `pseval.score_reference`.

    Args:
        scores: A model's scores.
        reference: The reference's scores on the same benchmark.

    Returns:
        summary_lib.Summary: The skill per proper score, in `PROPER_METRIC_NAMES` order, overall
        and in each length bucket.

    Raises:
        ValueError: If the two come from different benchmarks or do not score the same prefixes.
    """
    if scores.provenance.benchmark != reference.provenance.benchmark:
        raise ValueError('The scores and the reference scores come from different benchmarks')
    keys = [field for field, _ in artifact.PREFIX_FIELDS]
    if set(scores.frame[keys].itertuples(index=False)) != set(
        reference.frame[keys].itertuples(index=False)
    ):
        raise ValueError('The scores and the reference scores do not score the same prefixes')
    names = list(catalog.PROPER_METRIC_NAMES)
    return summary_lib.summarize(frame=scores.frame, names=names).skill(
        summary_lib.summarize(frame=reference.frame, names=names)
    )
