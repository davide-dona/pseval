import pathlib
from collections.abc import Mapping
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


class GenerationsWriter(artifact.ArtifactWriter[forecast_lib.Forecast]):
    """A generations file, open for writing, one block of forecasts per batch, its provenance
    naming the model and the task that produced the generations."""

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

    @staticmethod
    def _encode(item: forecast_lib.Forecast) -> dict[str, Any]:
        samples = [
            {
                'activities': suffix.activities,
                'inter_event_minutes': suffix.inter_event_minutes,
                'truncated': truncated,
            }
            for suffix, truncated in zip(item, item.truncated.tolist(), strict=True)
        ]
        return artifact.prefix_fields(item.prefix_ref) | {'samples': samples}


class GenerationsReader(artifact.ArtifactReader[forecast_lib.Forecast]):
    """A generations file, open for reading one block of forecasts at a time.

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

    @staticmethod
    def _decode(row: Mapping[str, Any]) -> forecast_lib.Forecast:
        return forecast_lib.Forecast(
            prefix_ref=artifact.prefix_ref_of(row),
            suffixes=[
                forecast_lib.PredictedSuffix(
                    activities=sample['activities'],
                    inter_event_minutes=sample['inter_event_minutes'],
                )
                for sample in row['samples']
            ],
            truncated=[sample['truncated'] for sample in row['samples']],
        )
