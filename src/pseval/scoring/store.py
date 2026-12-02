import dataclasses
import pathlib
import types
from typing import Self

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval import record as record_lib
from pseval.metrics import columns as metric_columns
from pseval.scoring import summary as summary_lib

# The scores file: one row per test prefix, every metric a column.
SCHEMA = pa.schema(
    [
        ('case_id', pa.large_string()),
        ('prefix_len', pa.int64()),
        ('suffix_len', pa.int64()),
        *((key, pa.float64()) for key in metric_columns.METRIC_KEYS),
    ]
)
# Rows buffered before a row group of the scores file is written.
_ROW_GROUP = 16_384


class ScoresWriter:
    """A scores file, open for writing.

    Used as a context manager. Rows go to a `.partial` file beside the destination, which
    replaces the destination only when the block ends without an exception. A failure removes the
    partial file and leaves any earlier scores file untouched.
    """

    def __init__(self, path: pathlib.Path, record: record_lib.Record) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            record: The model, the benchmark, and the generations file that were scored.
        """
        self._path = path
        self._partial = path.with_name(f'{path.name}.partial')
        self._writer = pq.ParquetWriter(where=self._partial, schema=record.attach_to(SCHEMA))
        self._buffered: list[pd.DataFrame] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        try:
            if exception_type is None and self._buffered:
                self._flush()
            self._writer.close()
        except BaseException:
            self._partial.unlink(missing_ok=True)
            raise
        if exception_type is None:
            self._partial.replace(self._path)
        else:
            self._partial.unlink(missing_ok=True)

    def write(self, rows: pd.DataFrame) -> None:
        """Append scored prefixes, one row each holding every `SCHEMA` column.

        A row group is written once at least `_ROW_GROUP` rows are buffered.
        """
        self._buffered.append(rows)
        if sum(map(len, self._buffered)) >= _ROW_GROUP:
            self._flush()

    def _flush(self) -> None:
        rows = pd.concat(self._buffered, ignore_index=True)
        self._writer.write_table(pa.Table.from_pandas(rows, schema=SCHEMA, preserve_index=False))
        self._buffered = []


@dataclasses.dataclass(frozen=True, eq=False)
class Scores:
    """The contents of a scores file: one row per test prefix, and its record."""

    frame: pd.DataFrame
    record: record_lib.Record

    def summary(self) -> summary_lib.Summary:
        """Equal-weight means overall, by prefix length, and by true suffix length."""
        return summary_lib.summarize(self.frame, list(metric_columns.METRIC_KEYS))


class ScoresReader:
    """A scores file, open for reading.

    Used as a context manager.
    """

    def __init__(self, path: pathlib.Path) -> None:
        """
        Raises:
            ValueError: If it is not a pseval scores file.
        """
        self._parquet = pq.ParquetFile(path)
        try:
            if not self._parquet.schema_arrow.remove_metadata().equals(SCHEMA):
                raise ValueError(f'{path} does not have the scores schema of this pseval version')
            self._record = record_lib.Record.from_schema(self._parquet.schema_arrow)
        except Exception:
            self._parquet.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        self._parquet.close()

    @property
    def record(self) -> record_lib.Record:
        return self._record

    def read(self) -> Scores:
        """Read every row of the file."""
        return Scores(frame=self._parquet.read().to_pandas(), record=self._record)
