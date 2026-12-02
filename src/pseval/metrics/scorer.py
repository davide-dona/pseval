import dataclasses
import functools
import itertools
import json
import pathlib
from collections.abc import Iterable, Sequence
from typing import Self

import declarray
import numpy as np
import pandas as pd

from pseval import data
from pseval.metrics import columns as metric_columns
from pseval.metrics import inputs as inputs_lib
from pseval.metrics import signature

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True, eq=False)
class Scorer:
    """The scorer fitted on a benchmark's train split, and the scoring it drives.

    `vocabulary` names every activity a draw may hold, `max_suffix_length` caps every draw, and
    `kernel` is the signature kernel calibrated on train. Both Declare models are mined on train,
    on activity names: `hard` holds the rules full conformance checks, and `soft` every rule
    witnessed in some train trace, whose non-vacuous satisfaction the support score forecasts.
    """

    vocabulary: tuple[str, ...]
    max_suffix_length: int
    hard: declarray.DeclareModel
    soft: declarray.DeclareModel
    kernel: signature.SignatureKernel

    @classmethod
    def fit(
        cls,
        train: data.Log,
        *,
        max_suffix_length: int,
        declare_hard_min_support: float,
        declare_hard_min_confidence: float,
        declare_max_cardinality: int,
    ) -> Self:
        """Fit the vocabulary, mine both Declare models, and calibrate the signature kernel.

        Args:
            train: The train split.
            max_suffix_length: The length cap of every draw.
            declare_hard_min_support: Least non-vacuous support a hard constraint reaches.
            declare_hard_min_confidence: Least confidence a hard constraint reaches.
            declare_max_cardinality: Largest occurrence count of the cardinality templates of
                both models.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        events = train.events
        activities = events[data.ACTIVITY_KEY].astype(str)
        if (activities == UNK).any():
            raise ValueError(f'The train split holds an activity named {UNK}')
        vocabulary = (*sorted(activities.unique().tolist()), UNK)
        traces = activities.groupby(events[data.CASE_KEY], sort=False).agg(list).tolist()
        hard = declarray.mine(
            traces,
            min_support=declare_hard_min_support,
            min_confidence=declare_hard_min_confidence,
            max_cardinality=declare_max_cardinality,
        )
        soft = _mine_soft(traces, max_cardinality=declare_max_cardinality)
        kernel = _fit_kernel(train, vocabulary=vocabulary)
        return cls(
            vocabulary=vocabulary,
            max_suffix_length=max_suffix_length,
            hard=hard,
            soft=soft,
            kernel=kernel,
        )

    def save(self, *, path: pathlib.Path, hard: pathlib.Path, soft: pathlib.Path) -> None:
        """Write the fitted scorer as a benchmark stores it.

        Args:
            path: Destination of the vocabulary, length cap, and kernel calibration.
            hard: Destination of the hard Declare model, on activity names.
            soft: Destination of the soft Declare model, on activity names.
        """
        self.hard.save(hard)
        self.soft.save(soft)
        payload = {
            'vocabulary': list(self.vocabulary),
            'max_suffix_length': self.max_suffix_length,
            'signature_kernel': self.kernel.as_dict(),
        }
        path.write_text(json.dumps(payload, indent=4) + '\n')

    @classmethod
    def load(cls, *, path: pathlib.Path, hard: pathlib.Path, soft: pathlib.Path) -> Self:
        """Read a fitted scorer written by `save`."""
        payload = json.loads(path.read_bytes())
        return cls(
            vocabulary=tuple(payload['vocabulary']),
            max_suffix_length=int(payload['max_suffix_length']),
            hard=declarray.DeclareModel.load(hard),
            soft=declarray.DeclareModel.load(soft),
            kernel=signature.SignatureKernel.from_dict(payload['signature_kernel']),
        )

    @functools.cached_property
    def axes(self) -> dict[str, int]:
        """Each vocabulary name to its index, its signature kernel axis."""
        return {name: index for index, name in enumerate(self.vocabulary)}

    @functools.cached_property
    def hard_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the hard Declare model."""
        return declarray.Checker(self.hard)

    @functools.cached_property
    def soft_checker(self) -> declarray.Checker:
        """A checker of activity name traces against the soft Declare model."""
        return declarray.Checker(self.soft)

    def require_forecast(
        self, prefix: data.Prefix, forecast: data.Forecast, *, num_samples: int
    ) -> None:
        """Require one prefix's forecast to honor the protocol contract.

        Args:
            prefix: The prefix.
            forecast: Its forecast.
            num_samples: How many draws the prefix was asked for.

        Raises:
            ValueError: On `num_samples` below two, a wrong draw count, an activity outside the
                vocabulary, a negative or non-finite time, or a draw longer than the cap.
        """
        if num_samples < 2:
            raise ValueError('Every metric needs at least two draws per prefix')
        if len(forecast) != num_samples:
            raise ValueError(f'{prefix} has {len(forecast)} draws instead of {num_samples}')
        if forecast.lengths.max() > self.max_suffix_length:
            raise ValueError(f'{prefix} has a draw longer than the cap of {self.max_suffix_length}')
        outside = {name for names in forecast.activities for name in names}.difference(self.axes)
        if outside:
            raise ValueError(f'{prefix} has draws outside the vocabulary: {sorted(outside)!r}')
        minutes = np.concatenate(
            [np.zeros(0), *(draw.inter_event_time_minutes for draw in forecast)]
        )
        if not np.isfinite(minutes).all() or (minutes < 0).any():
            raise ValueError(f'{prefix} has a negative or non-finite draw time')

    def score(
        self,
        log: data.Log,
        forecasts: Sequence[tuple[data.Prefix, data.Forecast]],
        *,
        num_samples: int,
    ) -> pd.DataFrame:
        """Score a batch of prefixes against their observed suffixes.

        Observed activities outside the vocabulary, unseen in train, are scored as `UNK`.

        Args:
            log: The split the prefixes were taken from.
            forecasts: Each prefix and its forecast.
            num_samples: How many draws each prefix was asked for.

        Returns:
            One row per prefix in input order, one float64 column per `METRIC_KEYS` entry.

        Raises:
            ValueError: If a forecast breaks the protocol contract, as `require_forecast` checks.
        """
        for prefix, forecast in forecasts:
            self.require_forecast(prefix, forecast, num_samples=num_samples)
        batch = inputs_lib.MetricInputs.of_batch(
            [self._pairing(log, prefix, forecast) for prefix, forecast in forecasts],
            hard_checker=self.hard_checker,
            soft_checker=self.soft_checker,
            kernel=self.kernel,
            axes=self.axes,
        )
        return pd.DataFrame(
            [metric_columns.PrefixScores.of(inputs) for inputs in batch],
            columns=list(metric_columns.METRIC_KEYS),
            dtype=np.float64,
        )

    def _pairing(
        self, log: data.Log, prefix: data.Prefix, forecast: data.Forecast
    ) -> inputs_lib.Pairing:
        """Join one prefix's forecast with its prefix and observed suffix from `log`."""
        observed = log.suffix(prefix)
        return inputs_lib.Pairing(
            prefix=prefix,
            prefix_activities=self._known(log.prefix_activities(prefix)),
            forecast=forecast,
            observed=data.Suffix(
                activities=self._known(observed.activities),
                inter_event_time_minutes=observed.inter_event_time_minutes,
            ),
        )

    def _known(self, names: Iterable[str]) -> tuple[str, ...]:
        """The names, those outside the vocabulary as `UNK`."""
        return tuple(name if name in self.axes else UNK for name in names)


def _mine_soft(traces: list[list[str]], *, max_cardinality: int) -> declarray.DeclareModel:
    """Mine every rule some train trace witnesses, at confidence 0.

    A support of one trace in the split keeps exactly the witnessed rules, whose non-vacuous
    satisfaction the support score forecasts.
    """
    return declarray.mine(
        traces,
        min_support=1.0 / len(traces),
        min_confidence=0.0,
        max_cardinality=max_cardinality,
    )


def _fit_kernel(train: data.Log, *, vocabulary: tuple[str, ...]) -> signature.SignatureKernel:
    """Calibrate the signature kernel on the longest suffix of every training case.

    A case's longest suffix follows its first event, since every prefix holds at least one event,
    so its inter-event times are all measured from a real preceding event.
    """
    minutes = train.inter_event_minutes()
    suffixes = [minutes[a + 1 : b] for a, b in itertools.pairwise(train.case_offsets)]
    return signature.SignatureKernel.fit(suffixes, alphabet=len(vocabulary))
