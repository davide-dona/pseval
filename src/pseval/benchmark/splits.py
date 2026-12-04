import pathlib
from collections.abc import Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval import ragged

# The column holding each case's shortest scored prefix length, after `case_id`.
_SHORTEST_PREFIX_LENGTH = 'shortest_prefix_length'
# The last column, holding each case's events as a list of structs, one per event.
_EVENTS = 'events'


def check_case_columns(columns: Iterable[str]) -> None:
    """Refuse case columns that take the name of a column the split format adds.

    Args:
        columns: The case columns of a split.

    Raises:
        ValueError: If a case column is named `shortest_prefix_length` or `events`.
    """
    reserved = sorted({_SHORTEST_PREFIX_LENGTH, _EVENTS}.intersection(columns))
    if reserved:
        raise ValueError(f'The case columns {reserved} are reserved by the split format')


def write_split(
    log: log_lib.Log, path: pathlib.Path, provenance: provenance_lib.Provenance
) -> None:
    """Write one split of a benchmark, one row per case in log order.

    The row holds the case's columns, its shortest scored prefix length after `case_id`, and
    last its events as a list of structs.

    Args:
        log: The split.
        path: Destination file.
        provenance: The benchmark's provenance, stored in the split's metadata.

    Raises:
        ValueError: If a case column takes the name of a column the format adds.
    """
    cases = log.cases()
    check_case_columns(cases.columns)
    events = pa.Table.from_pandas(log.events(), preserve_index=False).to_struct_array()
    nested = pa.LargeListArray.from_arrays(
        pa.array(log.case_offsets(), pa.int64()), events.combine_chunks()
    )
    table = pa.Table.from_pandas(cases, preserve_index=False)
    table = table.add_column(
        1, _SHORTEST_PREFIX_LENGTH, pa.array(log.shortest_prefix_lengths(), pa.int64())
    )
    # The pandas metadata describes the case frame alone, not the file.
    table = table.append_column(_EVENTS, nested).replace_schema_metadata()
    pq.write_table(table.cast(provenance.stamp(table.schema)), path)


def read_split(path: pathlib.Path) -> log_lib.Log:
    """Read one split written by `write_split`.

    Args:
        path: The split file.

    Returns:
        log_lib.Log: The split's cases, events, and scored prefixes.
    """
    table = pq.read_table(path)
    nested = table.column(_EVENTS).combine_chunks()
    return log_lib.Log(
        cases=table.drop_columns([_SHORTEST_PREFIX_LENGTH, _EVENTS]).to_pandas(),
        events=pa.Table.from_struct_array(pc.list_flatten(nested)).to_pandas(),
        case_offsets=ragged.offsets(pc.list_value_length(nested).to_numpy()),
        shortest_prefix_lengths=table.column(_SHORTEST_PREFIX_LENGTH).to_numpy(),
    )
