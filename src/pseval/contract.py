import dataclasses
import functools
import json
import pathlib
from collections.abc import Iterable, Sequence
from typing import Self

import numpy as np

from pseval import data

# The vocabulary entry an activity unseen in the train split is scored as.
UNK = 'UNK'


@dataclasses.dataclass(frozen=True)
class Contract:
    """What every forecast of a benchmark must honor, fitted on its train split.

    Attributes:
        vocabulary: Every activity name a sample may hold: the train activities, sorted, then
            `UNK`. An observed activity unseen in train is scored as `UNK`.
        max_suffix_length: The most events a sample may hold, the length of the longest case kept.
    """

    vocabulary: tuple[str, ...]
    max_suffix_length: int

    @classmethod
    def fit(cls, train: data.Log, *, max_suffix_length: int) -> Self:
        """Read the vocabulary off the train split.

        Args:
            train: The train split.
            max_suffix_length: The length cap of every sample.

        Returns:
            Contract: The contract of the benchmark.

        Raises:
            ValueError: If the train split holds an activity named `UNK`.
        """
        activities = set(train.activities().tolist())
        if UNK in activities:
            raise ValueError(f'The train split holds an activity named {UNK}')
        return cls(vocabulary=(*sorted(activities), UNK), max_suffix_length=max_suffix_length)

    def save(self, path: pathlib.Path) -> None:
        """Write this contract as JSON.

        Args:
            path: Destination file.
        """
        payload = {'vocabulary': list(self.vocabulary), 'max_suffix_length': self.max_suffix_length}
        path.write_text(json.dumps(payload, indent=4) + '\n')

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a contract written by `save`.

        Args:
            path: The JSON file.

        Returns:
            Contract: The stored contract.
        """
        payload = json.loads(path.read_bytes())
        return cls(
            vocabulary=tuple(payload['vocabulary']),
            max_suffix_length=int(payload['max_suffix_length']),
        )

    @functools.cached_property
    def axes(self) -> dict[str, int]:
        """Each vocabulary name to its index, its signature kernel axis."""
        return {name: index for index, name in enumerate(self.vocabulary)}

    def known(self, names: Iterable[str]) -> tuple[str, ...]:
        """Map activity names outside the vocabulary to `UNK`.

        Args:
            names: Activity names, such as an observed prefix or suffix.

        Returns:
            tuple[str, ...]: The names in order, those outside the vocabulary as `UNK`.
        """
        return tuple(name if name in self.axes else UNK for name in names)

    def require_forecasts(
        self,
        prefixes: Sequence[data.Prefix],
        forecasts: Sequence[data.Forecast],
        *,
        num_samples: int,
    ) -> None:
        """Require a model's forecasts for a batch of prefixes to honor the contract.

        Args:
            prefixes: The prefixes the model was asked about, in order.
            forecasts: The forecasts it returned.
            num_samples: How many samples each prefix was asked for.

        Raises:
            ValueError: On `num_samples` below two, a forecast count or order other than
                `prefixes`, a wrong sample count, an activity outside the vocabulary, a negative or
                non-finite time, or a sample longer than the cap.
        """
        if num_samples < 2:
            raise ValueError('Every metric needs at least two samples per prefix')
        if len(forecasts) != len(prefixes):
            raise ValueError(f'{len(forecasts)} forecasts answer {len(prefixes)} prefixes')
        for prefix, forecast in zip(prefixes, forecasts, strict=True):
            self._require_forecast(prefix=prefix, forecast=forecast, num_samples=num_samples)

    def _require_forecast(
        self, prefix: data.Prefix, forecast: data.Forecast, *, num_samples: int
    ) -> None:
        """Require one forecast to answer `prefix` within the contract."""
        if forecast.prefix != prefix:
            raise ValueError(f'The forecast of {prefix} answers {forecast.prefix}')
        if len(forecast) != num_samples:
            raise ValueError(f'{prefix} has {len(forecast)} samples instead of {num_samples}')
        if forecast.lengths.max() > self.max_suffix_length:
            raise ValueError(
                f'{prefix} has a sample longer than the cap of {self.max_suffix_length}'
            )
        outside = {name for names in forecast.activities for name in names}.difference(self.axes)
        if outside:
            raise ValueError(f'{prefix} has samples outside the vocabulary: {sorted(outside)!r}')
        minutes = np.concatenate(
            [np.zeros(0), *(sample.inter_event_minutes for sample in forecast)]
        )
        if not np.isfinite(minutes).all() or (minutes < 0).any():
            raise ValueError(f'{prefix} has a negative or non-finite sample time')
