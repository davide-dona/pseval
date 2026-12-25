import abc
import json
import pathlib
import types
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Self

import pyarrow as pa
import pyarrow.parquet as pq

from suffixeval import _provenance as provenance_lib
from suffixeval._log import case as case_lib
from suffixeval._log import log as log_lib


def write_json(path: pathlib.Path, payload: Any) -> None:
    """Write a JSON file, in the one format every JSON file suffixeval writes uses.

    Args:
        path: The destination file.
        payload: The JSON-serializable content.
    """
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def read_json(path: pathlib.Path) -> Any:
    """Read a JSON file written by `write_json`.

    Args:
        path: The JSON file.

    Returns:
        Any: The decoded content.
    """
    return json.loads(path.read_text())


class ArtifactWriter[T](abc.ABC):
    """A Parquet artifact of one row per prefix, open for appending rows, its `Provenance` in the
    schema metadata.

    Used as a context manager. Rows go to a `.partial` file beside the destination, which
    replaces the destination only when the `with` block ends without an exception. A failure
    removes the partial file and leaves any earlier artifact untouched. Each subclass passes the
    schema and Parquet options of the file format its module owns, and encodes one item as one
    row.
    """

    def __init__(
        self,
        path: pathlib.Path,
        provenance: provenance_lib.Provenance,
        schema: pa.Schema,
        parquet_options: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: Where the artifact comes from.
            schema: The columns of every row, without the provenance.
            parquet_options: Keyword arguments of `pq.ParquetWriter`, such as the compression and
                column encodings.
        """
        self._path = path
        self._partial = path.with_name(f'{path.name}.partial')
        self._schema = schema
        self._writer = pq.ParquetWriter(
            where=self._partial, schema=provenance.stamp(schema), **(parquet_options or {})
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
            self._writer.close()
        except BaseException:
            self._partial.unlink(missing_ok=True)
            raise
        if exception_type is None:
            self._partial.replace(self._path)
        else:
            self._partial.unlink(missing_ok=True)

    def write(self, items: Sequence[T]) -> None:
        """Append one row per item.

        Args:
            items: The items, in file order.
        """
        self._writer.write_table(
            pa.Table.from_pylist(list(map(self._encode, items)), schema=self._schema)
        )

    @staticmethod
    @abc.abstractmethod
    def _encode(item: T) -> dict[str, Any]:
        """The row of one item, by column name."""


class ArtifactReader[T](abc.ABC):
    """A Parquet artifact written by `ArtifactWriter`, open for reading.

    Used as a context manager. `batches` decodes the file a batch at a time, so a large file never
    sits in memory whole.
    """

    def __init__(self, path: pathlib.Path, schema: pa.Schema, *, content: str) -> None:
        """
        Args:
            path: The artifact.
            schema: The columns the artifact must hold, the schema it was written with.
            content: What the file must be, such as `'a point scores file'`, for the error message.

        Raises:
            ValueError: If the file's columns are not `schema`, or it holds no suffixeval
                provenance.
        """
        self._parquet = pq.ParquetFile(path)
        try:
            if not self._parquet.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError(f'{path} is not {content}, whose columns are {schema.names}')
            self._provenance = provenance_lib.Provenance.read(self._parquet.schema_arrow)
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
    def provenance(self) -> provenance_lib.Provenance:
        """Where the file comes from."""
        return self._provenance

    @property
    def num_prefixes(self) -> int:
        """How many prefixes the file holds, one per row."""
        return self._parquet.metadata.num_rows

    def batches(self, batch_size: int) -> Iterator[list[T]]:
        """Decode the file a batch at a time, in file order.

        Args:
            batch_size: The most items per batch, at least one.

        Yields:
            list[T]: The items of one batch, in file order.

        Raises:
            ValueError: If `batch_size` is below one.
        """
        if batch_size < 1:
            raise ValueError(f'batch_size must be at least one, got {batch_size}')
        for batch in self._parquet.iter_batches(batch_size=batch_size):
            yield list(map(self._decode, batch.to_pylist()))

    def read(self) -> list[T]:
        """Decode the whole file at once, holding it in memory.

        Returns:
            list[T]: Every item of the file, in file order.
        """
        return list(map(self._decode, self._parquet.read().to_pylist()))

    @staticmethod
    @abc.abstractmethod
    def _decode(row: Mapping[str, Any]) -> T:
        """The item one row holds, as `ArtifactWriter._encode` wrote it."""


# The columns naming a prefix, first in every artifact holding one row per prefix.
PREFIX_FIELDS = [('case_id', pa.large_string()), ('prefix_length', pa.int64())]


def prefix_fields(prefix_ref: log_lib.PrefixRef) -> dict[str, Any]:
    """The `PREFIX_FIELDS` values of the row answering a prefix, by column name.

    Args:
        prefix_ref: The prefix the row answers.

    Returns:
        dict[str, Any]: The row's `PREFIX_FIELDS` values.
    """
    return {'case_id': prefix_ref.case_id, 'prefix_length': prefix_ref.length}


def prefix_ref_of(row: Mapping[str, Any]) -> log_lib.PrefixRef:
    """The prefix a row answers, read from its `PREFIX_FIELDS` values.

    Args:
        row: A row holding the `PREFIX_FIELDS` columns, by column name.

    Returns:
        log_lib.PrefixRef: The prefix the row answers.
    """
    return log_lib.PrefixRef(case_id=case_lib.CaseId(row['case_id']), length=row['prefix_length'])
