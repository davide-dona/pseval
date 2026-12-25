from collections.abc import Sequence

from suffixeval._log import case as case_lib
from suffixeval._model import answers as answers_lib
from suffixeval.probabilistic import _forecast as forecast_lib
from suffixeval.probabilistic import _model as model_lib


def sampler(
    model: model_lib.SuffixModel, *, num_samples: int
) -> answers_lib.AnswerPrefixes[forecast_lib.Forecast]:
    """Fix how many suffixes a model samples per prefix, and check that it samples that many.

    Args:
        model: The model to sample.
        num_samples: Samples per prefix, at least one.

    Returns:
        answers_lib.AnswerPrefixes[forecast_lib.Forecast]: Samples the model for one batch of
        prefixes, raising `ValueError` on a forecast with another sample count.

    Raises:
        ValueError: If `num_samples` is below one.
    """
    if num_samples < 1:
        raise ValueError(f'A model needs at least one sample per prefix, got {num_samples}')

    def sample(prefixes: Sequence[case_lib.Prefix]) -> list[forecast_lib.Forecast]:
        forecasts = model.sample(prefixes, num_samples)
        for forecast in forecasts:
            if len(forecast) != num_samples:
                raise ValueError(
                    f'{forecast.prefix_ref} has {len(forecast)} samples instead of {num_samples}'
                )
        return forecasts

    return sample
