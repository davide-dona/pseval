import pathlib
import tempfile

import numpy as np
import torch

from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval import ragged
from pseval.benchmark import benchmark as benchmark_lib
from pseval.benchmark import hub
from pseval.generation import generate
from pseval.model import forecast as forecast_lib
from pseval.model import protocol
from pseval.scoring import score
from pseval.scoring import store as scoring_store

# The seed of the reference's sampling, so its scores are the same in every run.
_SEED = 42


def score_reference(
    benchmark: benchmark_lib.Benchmark,
    path: str | pathlib.Path,
    *,
    workers: int | None = None,
    device: str | torch.device = 'cuda',
) -> pathlib.Path:
    """Score the unconditional reference on a benchmark and write its scores file, the reference
    `pseval.skill` compares a model's scores with.

    The reference is generated and scored through `generate` and `score`, exactly like any other
    model; its generations are not kept.

    Args:
        benchmark: The benchmark to score the reference on.
        path: Destination file. An existing file is replaced only once scoring succeeds.
        workers: Scoring processes, as `score` defaults them when None.
        device: The device the signature kernels are solved on.

    Returns:
        pathlib.Path: `path`.
    """
    path = pathlib.Path(path)
    with tempfile.TemporaryDirectory() as temporary:
        generations = generate.generate(
            model=_Unconditional(train=benchmark.train, seed=_SEED),
            benchmark=benchmark,
            path=pathlib.Path(temporary) / 'generations.parquet',
            model_name='unconditional',
        )
        return score.score(
            generations=generations,
            benchmark=benchmark,
            path=path,
            workers=workers,
            device=device,
        )


def published_reference(name: hub.Published | str) -> scoring_store.Scores:
    """Read the reference scores of a published benchmark, downloading them from the Hugging Face
    Hub unless they are cached.

    Args:
        name: A member of `pseval.Published`, or its value such as `'sepsis'`.

    Returns:
        scoring_store.Scores: The unconditional reference's scores on the benchmark, as this
        release pins them.

    Raises:
        ValueError: If `name` is not published, or the download is not the pinned file.
        RuntimeError: If this pseval pins nothing for the benchmark.
    """
    published = hub.published(name)
    expected = hub.pinned(published).reference
    path = hub.download_reference(published)
    actual = provenance_lib.digest(path)
    if actual != expected:
        raise ValueError(
            f'The {str(published)!r} reference scores have digest {actual[:12]}, '
            f'not the pinned {expected[:12]}'
        )
    return scoring_store.Scores.read(path)


class _Unconditional(protocol.SuffixModel):
    """The unconditional reference model, which `score_reference` scores.

    It samples real train suffixes regardless of the prefix: each sample is the observed suffix,
    activities and inter-event minutes, of a train prefix drawn uniformly from all of them.
    The resulting forecast is the marginal suffix distribution over train prefixes.
    """

    def __init__(self, train: log_lib.Log, *, seed: int) -> None:
        """Collect the suffix of every train prefix.

        Args:
            train: The train split.
            seed: Seed of the generator every `sample` call draws from.
        """
        self._rng = np.random.default_rng(seed)
        self._activities = train.activities()
        self._minutes = train.inter_event_minutes()
        # [N] The first and the past-the-end event row of each train prefix's suffix.
        self._starts, self._stops = train.suffix_rows()

    def sample(
        self, prefixes: log_lib.PrefixBatch, num_samples: int
    ) -> list[forecast_lib.Forecast]:
        """Sample `num_samples` train suffixes per prefix, independently and with replacement.

        Args:
            prefixes: The prefixes, whose events are ignored.
            num_samples: Samples per prefix.

        Returns:
            list[forecast_lib.Forecast]: One forecast per prefix, in batch order.
        """
        # [prefixes * num_samples] The train suffix each sample copies, prefix after prefix.
        chosen = self._rng.integers(len(self._starts), size=len(prefixes) * num_samples)
        # `offsets` is `[prefixes * num_samples + 1]`: where each sample starts among the events.
        rows, offsets = ragged.gather(starts=self._starts[chosen], stops=self._stops[chosen])
        activities, minutes = self._activities[rows], self._minutes[rows]
        forecasts = []
        for index, prefix_ref in enumerate(prefixes.prefix_refs):
            sample_offsets = offsets[index * num_samples : (index + 1) * num_samples + 1]
            start, stop = sample_offsets[0], sample_offsets[-1]
            forecasts.append(
                forecast_lib.Forecast(
                    prefix_ref=prefix_ref,
                    activities=activities[start:stop],
                    inter_event_minutes=minutes[start:stop],
                    offsets=sample_offsets - start,
                )
            )
        return forecasts
