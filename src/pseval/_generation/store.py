import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

from pseval import _artifact as artifact
from pseval import _provenance as provenance_lib
from pseval._model import forecast as forecast_lib

# The generations file: one row per test prefix; samples are nested as a list of structs, each
# holding one suffix's activity names, float64 inter-event minutes, and truncation flag.
# Observed suffixes are not stored: scoring reads them from the task.
SCHEMA = pa.schema(
    [
        *artifact.PREFIX_FIELDS,
        (
            'samples',
            pa.list_(
                pa.field(
                    name='element',
                    type=pa.struct(
                        [
                            (
                                'activities',
                                pa.list_(pa.field(name='element', type=pa.string())),
                            ),
                            (
                                'inter_event_minutes',
                                pa.list_(pa.field(name='element', type=pa.float64())),
                            ),
                            ('truncated', pa.bool_()),
                        ]
                    ),
                )
            ),
        ),
    ]
)


class GenerationsWriter(artifact.ArtifactWriter):
    """A generations file, open for writing, one block per batch, its provenance naming the model
    and the task that produced the generations."""

    # The `pq.ParquetWriter` options of the generations file.
    _PARQUET_OPTIONS = {
        'compression': 'zstd',
        'compression_level': 9,
        # Nested Parquet columns are named by their path in `SCHEMA`, `list.element` per list.
        'use_dictionary': ['samples.list.element.activities.list.element'],
        # Byte stream split compresses floats better than the plain encoding.
        'use_byte_stream_split': ['samples.list.element.inter_event_minutes.list.element'],
    }

    def __init__(self, path: pathlib.Path, provenance: provenance_lib.Provenance) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model and the task that produced the generations.
        """
        super().__init__(
            path=path, provenance=provenance, schema=SCHEMA, parquet_options=self._PARQUET_OPTIONS
        )

    def write(self, forecasts: Sequence[forecast_lib.Forecast]) -> None:
        """Write one batch of forecasts as one block.

        Args:
            forecasts: The batch's forecasts, one row each.
        """
        self._write_table(self._encode(forecasts))

    @staticmethod
    def _encode(forecasts: Sequence[forecast_lib.Forecast]) -> pa.Table:
        """Turn a batch of forecasts into a generations file table, one row per forecast."""
        return pa.Table.from_pylist(
            [_forecast_to_row(forecast) for forecast in forecasts], schema=SCHEMA
        )


class GenerationsReader(artifact.ArtifactReader):
    """A generations file, open for reading, one block of forecasts at a time.

    Use it as a context manager. `read_block` decodes one block, so a large file never sits in
    memory whole. Each process that reads the file opens its own reader.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        """
        Args:
            path: The generations file.

        Raises:
            ValueError: If the file is not a generations file, or it holds no pseval provenance.
        """
        super().__init__(path=pathlib.Path(path), schema=SCHEMA)

    @property
    def num_blocks(self) -> int:
        """How many blocks the file holds, the units scoring splits it into."""
        return self._parquet.num_row_groups

    @property
    def num_prefixes(self) -> int:
        """How many prefixes the file answers, one per row."""
        return self._parquet.metadata.num_rows

    def read_block(self, index: int) -> list[forecast_lib.Forecast]:
        """Decode one block.

        Args:
            index: The block, in `[0, num_blocks)`.

        Returns:
            list[forecast_lib.Forecast]: The block's forecasts, in file order.
        """
        return self._decode(self._parquet.read_row_group(index))

    def read(self) -> list[forecast_lib.Forecast]:
        """Decode every block at once, holding all the samples in memory.

        Returns:
            list[forecast_lib.Forecast]: Every forecast of the file, in file order.
        """
        return self._decode(self._parquet.read())

    @staticmethod
    def _decode(table: pa.Table) -> list[forecast_lib.Forecast]:
        """Turn generations file rows back into forecasts, one per row."""
        return [_row_to_forecast(row) for row in table.to_pylist()]


def _forecast_to_row(forecast: forecast_lib.Forecast) -> dict[str, Any]:
    """The generations file row of one forecast."""
    samples = [
        {
            'activities': suffix.activities,
            'inter_event_minutes': suffix.inter_event_minutes,
            'truncated': truncated,
        }
        for suffix, truncated in zip(forecast, forecast.truncated.tolist(), strict=True)
    ]
    return artifact.prefix_fields(forecast.prefix_ref) | {'samples': samples}


def _row_to_forecast(row: Mapping[str, Any]) -> forecast_lib.Forecast:
    """The forecast one generations file row holds, as `_forecast_to_row` wrote it."""
    return forecast_lib.Forecast(
        prefix_ref=artifact.prefix_ref_of(row),
        suffixes=[
            forecast_lib.PredictedSuffix(
                activities=sample['activities'], inter_event_minutes=sample['inter_event_minutes']
            )
            for sample in row['samples']
        ],
        truncated=[sample['truncated'] for sample in row['samples']],
    )
