import pandas as pd

from pseval import record as record_lib
from pseval.benchmark import benchmark as benchmark_lib
from pseval.metrics import catalog
from pseval.scoring import store as scoring_store
from pseval.scoring import summary as summary_lib


def _bucket_skill(model: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    names = list(catalog.PROPER_METRIC_NAMES)
    return pd.concat([model[['prefixes']], 1.0 - model[names] / reference[names]], axis=1)


def skill(scores: scoring_store.Scores, benchmark: benchmark_lib.Benchmark) -> summary_lib.Summary:
    """Return the skill of every proper score against the unconditional reference, overall and
    by length.

    The skill is `1 - mean / reference mean`: zero for the reference, one for a perfect score,
    negative when worse than the reference. Ranking by skill equals ranking by the mean. Every
    proper score is a fair estimator, so the skill compares models sampled with any sample count.

    Args:
        scores: A model's scores on `benchmark`.
        benchmark: The benchmark holding the reference scores.

    Returns:
        summary_lib.Summary: The skill per proper score, in `PROPER_METRIC_NAMES` order, overall
        and in each length bucket.

    Raises:
        ValueError: If the scores belong to another benchmark.
    """
    scores.record.require_input(role=record_lib.InputRole.BENCHMARK, expected=benchmark.digest)
    reference = scoring_store.Scores.read(benchmark_lib.reference_scores_path(benchmark))
    names = list(catalog.PROPER_METRIC_NAMES)
    model_means = summary_lib.summarize(frame=scores.frame, names=names)
    reference_means = summary_lib.summarize(frame=reference.frame, names=names)
    return summary_lib.Summary(
        prefixes=model_means.prefixes,
        overall=1.0 - model_means.overall / reference_means.overall,
        by_prefix_length=_bucket_skill(
            model=model_means.by_prefix_length, reference=reference_means.by_prefix_length
        ),
        by_suffix_length=_bucket_skill(
            model=model_means.by_suffix_length, reference=reference_means.by_suffix_length
        ),
    )
