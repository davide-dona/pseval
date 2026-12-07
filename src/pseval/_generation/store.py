import itertools
import pathlib
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pseval import _artifact as artifact
from pseval import _provenance as provenance_lib
from pseval import _ragged as ragged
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
        """Turn a batch of forecasts into a generations file table"""
        activities = np.concatenate([forecast.activities for forecast in forecasts])
        minutes = np.concatenate([forecast.inter_event_minutes for forecast in forecasts])
        truncated = np.concatenate([forecast.truncated for forecast in forecasts])
        sample_lengths = np.concatenate([forecast.lengths for forecast in forecasts])
        forecast_sizes = np.fromiter(map(len, forecasts), np.int64, len(forecasts))

        samples_type = SCHEMA.field('samples').type
        sample_type = samples_type.value_type
        # [samples + 1] Where each sample starts among the batch's events, shared by the names
        # and the times.
        event_offsets = pa.array(ragged.offsets(sample_lengths), type=pa.int32())
        sample_columns = [
            pa.ListArray.from_arrays(
                offsets=event_offsets,
                values=pa.array(activities, type=pa.string()),
                type=sample_type.field('activities').type,
            ),
            pa.ListArray.from_arrays(
                offsets=event_offsets,
                values=pa.array(minutes, type=pa.float64()),
                type=sample_type.field('inter_event_minutes').type,
            ),
            pa.array(truncated, type=pa.bool_()),
        ]
        samples = pa.ListArray.from_arrays(
            offsets=pa.array(ragged.offsets(forecast_sizes), type=pa.int32()),
            values=pa.StructArray.from_arrays(arrays=sample_columns, fields=list(sample_type)),
            type=samples_type,
        )
        columns = artifact.encode_prefix_refs([forecast.prefix_ref for forecast in forecasts])
        return pa.Table.from_pydict(mapping=columns | {'samples': samples}, schema=SCHEMA)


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
        """Turn generations file rows back into forecasts, column by column, each forecast's
        arrays being views of arrays shared by the whole table."""
        structs = table.column('samples').combine_chunks()
        names = pc.struct_field(structs.values, 'activities')
        # Decoded through the dictionary, so each distinct name is one shared string object.
        encoded = pc.dictionary_encode(names.values)
        activities = np.array(encoded.dictionary.to_pylist(), dtype=object)[
            encoded.indices.to_numpy()
        ]
        minutes = pc.struct_field(structs.values, 'inter_event_minutes').values.to_numpy()
        truncated = pc.struct_field(structs.values, 'truncated').to_numpy(zero_copy_only=False)
        # [samples + 1] Where each sample starts among the table's events, the same for the
        # names and the times, which are written with one set of offsets.
        event_offsets = names.offsets.to_numpy().astype(np.int64)
        forecasts = []
        for prefix_ref, (first, last) in zip(
            artifact.decode_prefix_refs(table),
            itertools.pairwise(structs.offsets.to_numpy().tolist()),
            strict=True,
        ):
            start, stop = event_offsets[first], event_offsets[last]
            forecasts.append(
                forecast_lib.Forecast(
                    prefix_ref=prefix_ref,
                    activities=activities[start:stop],
                    inter_event_minutes=minutes[start:stop],
                    offsets=event_offsets[first : last + 1] - start,
                    truncated=truncated[first:last],
                )
            )
        return forecasts
