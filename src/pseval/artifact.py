import pathlib
import types
from collections.abc import Mapping, Sequence
from typing import Any, Self

import pyarrow as pa
import pyarrow.parquet as pq

from pseval import data
from pseval import record as record_lib

# The columns naming a prefix, first in every artifact holding one row per prefix.
PREFIX_FIELDS = [('case_id', pa.large_string()), ('prefix_length', pa.int64())]


def prefix_columns(prefixes: Sequence[data.Prefix]) -> dict[str, list]:
    """The `PREFIX_FIELDS` columns of rows answering `prefixes`, by column name.

    Args:
        prefixes: One prefix per row.

    Returns:
        dict[str, list]: Each column of `PREFIX_FIELDS` as a list of row values.
    """
    return {
        'case_id': [prefix.case_id for prefix in prefixes],
        'prefix_length': [prefix.length for prefix in prefixes],
    }


def prefixes_from_table(table: pa.Table) -> list[data.Prefix]:
    """The prefix each row of `table` answers, read from its `PREFIX_FIELDS` columns.

    Args:
        table: Rows holding the `PREFIX_FIELDS` columns.

    Returns:
        list[data.Prefix]: One prefix per row, in row order.
    """
    return [
        data.Prefix(case_id=case_id, length=length)
        for case_id, length in zip(
            table.column('case_id').to_pylist(),
            table.column('prefix_length').to_pylist(),
            strict=True,
        )
    ]


class ArtifactWriter:
    """A Parquet artifact, open for writing, its `Record` in the schema metadata.

    Used as a context manager. Row groups go to a `.partial` file beside the destination, which
    replaces the destination only when the block ends without an exception. A failure removes the
    partial file and leaves any earlier artifact untouched. Each subclass passes the schema and
    Parquet options of the file format its module owns.
    """

    def __init__(
        self,
        path: pathlib.Path,
        record: record_lib.Record,
        schema: pa.Schema,
        parquet_options: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            record: What the artifact was produced from.
            schema: The columns of every row group, without the record.
            parquet_options: Keyword arguments of `pq.ParquetWriter`, such as the compression and
                column encodings.
        """
        self._path = path
        self._partial = path.with_name(f'{path.name}.partial')
        self._writer = pq.ParquetWriter(
            where=self._partial, schema=record.attach_to(schema), **(parquet_options or {})
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        try:
            if exception_type is None:
                self._finish()
            self._writer.close()
        except BaseException:
            self._partial.unlink(missing_ok=True)
            raise
        if exception_type is None:
            self._partial.replace(self._path)
        else:
            self._partial.unlink(missing_ok=True)

    def _write_table(self, table: pa.Table) -> None:
        """Write one table as one row group."""
        self._writer.write_table(table)

    def _finish(self) -> None:
        """Write whatever is still buffered, once the block has succeeded."""


class ArtifactReader:
    """A Parquet artifact written by an `ArtifactWriter`, open for reading.

    Used as a context manager.
    """

    def __init__(self, path: pathlib.Path, schema: pa.Schema) -> None:
        """
        Args:
            path: The artifact.
            schema: The columns the artifact must hold, the schema it was written with.

        Raises:
            ValueError: If the file's columns are not `schema`, or it holds no pseval record.
        """
        self._parquet = pq.ParquetFile(path)
        try:
            if not self._parquet.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError(f'{path} does not hold the expected columns: {schema.names}')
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

    def read_table(self) -> pa.Table:
        """Read every row of the file at once."""
        return self._parquet.read()
