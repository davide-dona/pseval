import pathlib

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval import log as log_lib
from pseval import provenance as provenance_lib


def write_split(
    events: pd.DataFrame, path: pathlib.Path, provenance: provenance_lib.Provenance
) -> None:
    """Write one split of a benchmark.

    Args:
        events: The split's events, each case's rows consecutive and in time order, with the
            `log_lib.SHORTEST_PREFIX_LENGTH` column.
        path: Destination file.
        provenance: The benchmark's provenance, stored in the split's metadata.
    """
    table = pa.Table.from_pandas(events, preserve_index=False)
    pq.write_table(table.cast(provenance.stamp(table.schema)), path)


def read_split(path: pathlib.Path) -> log_lib.Log:
    """Read one split written by `write_split`.

    Args:
        path: The split file.

    Returns:
        log_lib.Log: The split's events and its scored prefixes.
    """
    return log_lib.Log(pd.read_parquet(path))
