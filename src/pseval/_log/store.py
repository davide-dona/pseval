import pathlib
from collections.abc import Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pseval import _ragged as ragged
from pseval._log import log as log_lib

# The columns holding each case's shortest and longest scored prefix lengths, after `case_id`.
_SHORTEST_PREFIX_LENGTH = 'shortest_prefix_length'
_LONGEST_PREFIX_LENGTH = 'longest_prefix_length'
# The last column, holding each case's events as a list of structs, one per event.
_EVENTS = 'events'


def check_case_columns(columns: Iterable[str]) -> None:
    """Refuse case columns that take the name of a column the log format adds.

    Args:
        columns: The case columns of a log.

    Raises:
        ValueError: If a case column is named `shortest_prefix_length`, `longest_prefix_length`,
            or `events`.
    """
    reserved = sorted(
        {_SHORTEST_PREFIX_LENGTH, _LONGEST_PREFIX_LENGTH, _EVENTS}.intersection(columns)
    )
    if reserved:
        raise ValueError(f'The case columns {reserved} are reserved by the log format')


def write(log: log_lib.Log, path: pathlib.Path) -> None:
    """Write a log, one row per case in log order.

    The row holds the case's columns, its shortest and longest scored prefix lengths after
    `case_id`, and last its events as a list of structs.

    Args:
        log: The log.
        path: Destination file.
    """
    cases = log.cases()
    events = pa.Table.from_pandas(log.events(), preserve_index=False).to_struct_array()
    nested = pa.LargeListArray.from_arrays(
        pa.array(log.case_offsets(), pa.int64()), events.combine_chunks()
    )
    table = pa.Table.from_pandas(cases, preserve_index=False)
    table = table.add_column(
        1, _SHORTEST_PREFIX_LENGTH, pa.array(log.shortest_prefix_lengths(), pa.int64())
    )
    table = table.add_column(
        2, _LONGEST_PREFIX_LENGTH, pa.array(log.longest_prefix_lengths(), pa.int64())
    )
    # The pandas metadata describes the case frame alone, not the file.
    table = table.append_column(_EVENTS, nested).replace_schema_metadata()
    pq.write_table(table, path)


def read(path: pathlib.Path) -> log_lib.Log:
    """Read a log written by `write`.

    Args:
        path: The log file.

    Returns:
        log_lib.Log: The log's cases, events, and scored prefixes.
    """
    table = pq.read_table(path)
    nested = table.column(_EVENTS).combine_chunks()
    return log_lib.Log(
        cases=table.drop_columns(
            [_SHORTEST_PREFIX_LENGTH, _LONGEST_PREFIX_LENGTH, _EVENTS]
        ).to_pandas(),
        events=pa.Table.from_struct_array(pc.list_flatten(nested)).to_pandas(),
        case_offsets=ragged.offsets(pc.list_value_length(nested).to_numpy()),
        shortest_prefix_lengths=table.column(_SHORTEST_PREFIX_LENGTH).to_numpy(),
        longest_prefix_lengths=table.column(_LONGEST_PREFIX_LENGTH).to_numpy(),
    )
