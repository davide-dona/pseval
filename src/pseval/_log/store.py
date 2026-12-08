import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval._log import case as case_lib
from pseval._log import log as log_lib

# The columns of every log file, one row per case, first and in this order. The case
# attributes follow as an `attributes` struct, and the event attributes as an `event_attributes`
# struct of lists, each only when the log holds some, since Parquet stores no empty struct.
_FIELDS = [
    ('case_id', pa.large_string()),
    ('shortest_prefix_length', pa.int64()),
    ('longest_prefix_length', pa.int64()),
    ('case_start', pa.timestamp('ns')),
    ('activities', pa.list_(pa.string())),
    ('resources', pa.list_(pa.string())),
    ('inter_event_minutes', pa.list_(pa.float64())),
]


def write(log: log_lib.Log, path: pathlib.Path) -> None:
    """Write a log, one row per case in log order.

    Args:
        log: The log, holding at least one case.
        path: Destination file.
    """
    pq.write_table(_encode(log), path)


def read(path: pathlib.Path) -> log_lib.Log:
    """Read a log written by `write`.

    Args:
        path: The log file.

    Returns:
        log_lib.Log: The log's cases and scored prefixes.
    """
    return _decode(pq.read_table(path))


def _encode(log: log_lib.Log) -> pa.Table:
    """Turn a log into a log file table, one row per case.

    Each column goes straight from its arrays to Arrow, a NaN becoming a missing value, since
    pandas marks a missing text with one.
    """
    cases = log.cases
    scored = [log.scored_prefix_lengths[case.case_id] for case in cases]
    values = {
        'case_id': [case.case_id for case in cases],
        'shortest_prefix_length': [lengths.start for lengths in scored],
        'longest_prefix_length': [lengths.stop - 1 for lengths in scored],
        'case_start': [case.case_start for case in cases],
        'activities': [case.activities for case in cases],
        'resources': [case.resources for case in cases],
        'inter_event_minutes': [case.inter_event_minutes for case in cases],
    }
    columns = {
        name: pa.array(values[name], type=type_, from_pandas=True) for name, type_ in _FIELDS
    }
    if cases[0].attributes:
        columns['attributes'] = _struct([case.attributes for case in cases])
    if cases[0].event_attributes:
        columns['event_attributes'] = _struct([case.event_attributes for case in cases])
    return pa.table(columns)


def _decode(table: pa.Table) -> log_lib.Log:
    """Turn log file rows back into a log, as `_encode` wrote it.

    Each event column comes back as one numpy array per case, keeping its type, None marking a
    missing text.
    """
    events = {
        name: _per_case(table.column(name).combine_chunks())
        for name in ('activities', 'resources', 'inter_event_minutes')
    }
    attributes = (
        table.column('attributes').to_pylist()
        if 'attributes' in table.column_names
        else [{}] * table.num_rows
    )
    event_attributes = {}
    if 'event_attributes' in table.column_names:
        struct = table.column('event_attributes').combine_chunks()
        event_attributes = {
            field.name: _per_case(struct.field(field.name)) for field in struct.type
        }
    cases = [
        case_lib.Case(
            case_id=case_lib.CaseId(case_id),
            case_start=pd.Timestamp(case_start),
            activities=events['activities'][index],
            resources=events['resources'][index],
            inter_event_minutes=events['inter_event_minutes'][index],
            attributes=attributes[index],
            event_attributes={name: column[index] for name, column in event_attributes.items()},
        )
        for index, (case_id, case_start) in enumerate(
            zip(
                table.column('case_id').to_pylist(),
                table.column('case_start').to_pylist(),
                strict=True,
            )
        )
    ]
    scored = zip(
        table.column('shortest_prefix_length').to_pylist(),
        table.column('longest_prefix_length').to_pylist(),
        strict=True,
    )
    return log_lib.Log(
        cases=cases,
        scored_prefix_lengths={
            case.case_id: range(shortest, longest + 1)
            for case, (shortest, longest) in zip(cases, scored, strict=True)
        },
    )


def _struct(rows: Sequence[Mapping[str, Any]]) -> pa.StructArray:
    """One struct column, a field per key of the rows, which all share the same keys."""
    names = list(rows[0])
    return pa.StructArray.from_arrays(
        [pa.array([row[name] for row in rows], from_pandas=True) for name in names], names=names
    )


def _per_case(column: pa.Array) -> np.ndarray:
    """A list column as an object array holding one numpy array per case."""
    return column.to_numpy(zero_copy_only=False)
