import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
import torch

from pseval import _artifact as artifact
from pseval import _ragged as ragged
from pseval._benchmark import benchmark as benchmark_lib
from pseval._benchmark.components import declare as declare_lib
from pseval._benchmark.components import vocabulary as vocabulary_lib
from pseval._log import log as log_lib
from pseval._model import forecast as forecast_lib
from pseval.metrics import _base as metrics_base
from pseval.metrics import _inputs as inputs_lib
from pseval.metrics._signature import embedding as embedding_lib


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """Scores forecasts for prefixes of one split against their observed suffixes.

    It holds everything scoring reads, so a worker process receives it once. Activities outside
    the vocabulary, unseen in train, are scored as `UNK`, whether a prefix, an observed suffix, or
    a sample holds them.

    Attributes:
        vocabulary: The benchmark's vocabulary, which codes every activity.
        declare: The benchmark's Declare model, which full conformance checks. A process that
            receives it before its checker is built builds its own on first use.
        embedding: The path embedding of the signature kernels.
        log: The split the prefixes are taken from, reduced to its cases and their offsets.
        codes: `[events]` int64 vocabulary code of each event of the split.
        inter_event_minutes: `[events]` float64 minutes before each event of the split.
    """

    vocabulary: vocabulary_lib.Vocabulary
    declare: declare_lib.DeclareModel
    embedding: embedding_lib.PathEmbedding
    log: log_lib.Log
    codes: np.ndarray
    inter_event_minutes: np.ndarray

    @classmethod
    def of(cls, benchmark: benchmark_lib.Benchmark, log: log_lib.Log) -> Self:
        """Build the scorer of a benchmark's split.

        Args:
            benchmark: The benchmark whose components score.
            log: The split of `benchmark` the scored prefixes are taken from.

        Returns:
            Scorer: The scorer of prefixes of `log`.
        """
        vocabulary = benchmark.vocabulary
        return cls(
            vocabulary=vocabulary,
            declare=benchmark_lib.declare_model(benchmark),
            # One activity axis per vocabulary entry.
            embedding=embedding_lib.PathEmbedding(
                time_scale=benchmark_lib.time_scale(benchmark).value,
                alphabet=len(vocabulary.names),
            ),
            # The codes and minutes stand in for the events, so they are held only once.
            log=log_lib.Log(
                cases=log.cases()[['case_id']],
                events=pd.DataFrame(index=pd.RangeIndex(log.case_offsets()[-1])),
                case_offsets=log.case_offsets(),
                shortest_prefix_lengths=log.shortest_prefix_lengths(),
                longest_prefix_lengths=log.longest_prefix_lengths(),
            ),
            codes=vocabulary.encode(log.activities()),
            inter_event_minutes=log.inter_event_minutes(),
        )

    def score(
        self, forecasts: Sequence[forecast_lib.Forecast], *, device: torch.device
    ) -> pd.DataFrame:
        """Score a batch of forecasts against the observed suffixes of their prefixes.

        The forecasts must have passed the checks of `_model.sampling.forecast_batches` when they
        were sampled.

        Args:
            forecasts: The forecasts to score, at least one, for prefixes of the scorer's split.
            device: The device the signature kernels are solved on.

        Returns:
            pd.DataFrame: One scores row per forecast in input order: the `artifact.PREFIX_FIELDS`
            columns, the int64 `suffix_length` of the observed suffix, then one float64 column per
            metric, in `metrics_base.metric_names()` order.
        """
        prefix_refs = [forecast.prefix_ref for forecast in forecasts]
        case_starts, suffix_starts, case_stops = self.log.prefix_rows(prefix_refs)
        # One lookup codes the samples of every forecast, then they are split per forecast.
        sample_codes = np.split(
            self.vocabulary.encode(np.concatenate([forecast.activities for forecast in forecasts])),
            ragged.offsets([len(forecast.activities) for forecast in forecasts])[1:-1],
        )
        pairings = [
            self._pairing(
                forecast=forecast,
                sample_codes=codes,
                case_start=case_start,
                suffix_start=suffix_start,
                case_stop=case_stop,
            )
            for forecast, codes, case_start, suffix_start, case_stop in zip(
                forecasts, sample_codes, case_starts, suffix_starts, case_stops, strict=True
            )
        ]
        batch = inputs_lib.MetricInputs.of_batch(
            pairings,
            declare_checker=self.declare.checker,
            embedding=self.embedding,
            alphabet=self.vocabulary.names,
            device=device,
        )
        keys = pd.DataFrame(
            artifact.encode_prefix_refs(prefix_refs) | {'suffix_length': case_stops - suffix_starts}
        )
        metrics = pd.DataFrame(
            [metrics_base.compute(inputs) for inputs in batch],
            columns=metrics_base.metric_names(),
            dtype=np.float64,
        )
        return pd.concat([keys, metrics], axis=1)

    def _pairing(
        self,
        forecast: forecast_lib.Forecast,
        sample_codes: np.ndarray,
        case_start: int,
        suffix_start: int,
        case_stop: int,
    ) -> inputs_lib.Pairing:
        """Join one forecast, its samples coded as `sample_codes`, with its prefix at rows
        `case_start:suffix_start` and its observed suffix at rows `suffix_start:case_stop`."""
        return inputs_lib.Pairing(
            prefix_ref=forecast.prefix_ref,
            prefix_codes=self.codes[case_start:suffix_start],
            codes=np.concatenate([sample_codes, self.codes[suffix_start:case_stop]]),
            inter_event_minutes=np.concatenate(
                [forecast.inter_event_minutes, self.inter_event_minutes[suffix_start:case_stop]]
            ),
            offsets=np.append(forecast.offsets, forecast.offsets[-1] + case_stop - suffix_start),
            truncated=forecast.truncated,
        )
