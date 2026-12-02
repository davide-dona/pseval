import itertools
import pathlib
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pseval import artifact, data
from pseval import record as record_lib

# The generations file: one row per test prefix, its samples nested as a list of structs, each
# holding one suffix's activity names, float32 inter-event minutes, and truncation flag. Observed
# suffixes are not stored: scoring reads them from the benchmark.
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
                                pa.list_(pa.field(name='element', type=pa.float32())),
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
    """A generations file, open for writing, one block per batch, its record naming the model and
    the benchmark that produced the generations.

    Used as a context manager, replacing the destination only once writing succeeds.
    """

    # The `pq.ParquetWriter` options of the generations file.
    _PARQUET_OPTIONS = {
        'compression': 'zstd',
        'compression_level': 9,
        # Nested Parquet columns are named by their path in `SCHEMA`, `list.element` per list.
        'use_dictionary': ['samples.list.element.activities.list.element'],
        # Byte stream split compresses floats better than the plain encoding.
        'use_byte_stream_split': ['samples.list.element.inter_event_minutes.list.element'],
    }

    def __init__(self, path: pathlib.Path, record: record_lib.Record) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            record: The model and the benchmark that produced the generations.
        """
        super().__init__(
            path=path, record=record, schema=SCHEMA, parquet_options=self._PARQUET_OPTIONS
        )

    def write(self, forecasts: Sequence[data.Forecast]) -> None:
        """Write one batch of forecasts as one block.

        Args:
            forecasts: The batch's forecasts, one row each.
        """
        self._write_table(self._encode(forecasts))

    @staticmethod
    def _encode(forecasts: Sequence[data.Forecast]) -> pa.Table:
        """Turn forecasts into generations file rows, one per forecast."""
        samples = [
            [
                {
                    'activities': list(sample.activities),
                    'inter_event_minutes': sample.inter_event_minutes.tolist(),
                    'truncated': sample.truncated,
                }
                for sample in forecast
            ]
            for forecast in forecasts
        ]
        columns = artifact.prefix_columns([forecast.prefix for forecast in forecasts])
        return pa.Table.from_pydict(mapping=columns | {'samples': samples}, schema=SCHEMA)


class GenerationsReader(artifact.ArtifactReader):
    """A generations file, open for reading, one block per Parquet row group.

    Used as a context manager, and opened once per process that reads it: each scoring worker
    opens its own and decodes the blocks it scores.
    """

    def __init__(self, path: pathlib.Path) -> None:
        """
        Args:
            path: The generations file.

        Raises:
            ValueError: If the file's columns are not `SCHEMA`, or it holds no pseval record.
        """
        super().__init__(path=path, schema=SCHEMA)

    @property
    def num_blocks(self) -> int:
        """How many blocks the file holds, the units scoring splits it into."""
        return self._parquet.num_row_groups

    @property
    def num_prefixes(self) -> int:
        """How many prefixes the file answers, one per row."""
        return self._parquet.metadata.num_rows

    def read_block(self, index: int) -> list[data.Forecast]:
        """Decode one block.

        Args:
            index: The block, in `[0, num_blocks)`.

        Returns:
            list[data.Forecast]: The block's forecasts, in file order.
        """
        return self._decode(self._parquet.read_row_group(index))

    def read(self) -> list[data.Forecast]:
        """Decode every block at once, holding all the samples in memory.

        Returns:
            list[data.Forecast]: Every forecast of the file, in file order.
        """
        return self._decode(self._parquet.read())

    @staticmethod
    def _decode(table: pa.Table) -> list[data.Forecast]:
        """Turn generations file rows back into forecasts, column by column, each sample's times
        being a view of one array shared by the whole table."""
        structs = table.column('samples').combine_chunks()
        names = pc.struct_field(structs.values, 'activities')
        # Decoded through the dictionary, so each distinct name is one shared string object.
        encoded = pc.dictionary_encode(names.values)
        events = np.array(encoded.dictionary.to_pylist(), dtype=object)[encoded.indices.to_numpy()]
        lists = pc.struct_field(structs.values, 'inter_event_minutes')
        times = lists.values.to_numpy().astype(np.float64)
        truncated = pc.struct_field(structs.values, 'truncated').to_pylist()
        samples = [
            data.Suffix(activities=events[a:b], inter_event_minutes=times[c:d], truncated=flag)
            for (a, b), (c, d), flag in zip(
                itertools.pairwise(names.offsets.to_numpy()),
                itertools.pairwise(lists.offsets.to_numpy()),
                truncated,
                strict=True,
            )
        ]
        return [
            data.Forecast(prefix=prefix, samples=tuple(samples[first:last]))
            for prefix, (first, last) in zip(
                artifact.prefixes_from_table(table),
                itertools.pairwise(structs.offsets.to_numpy()),
                strict=True,
            )
        ]
