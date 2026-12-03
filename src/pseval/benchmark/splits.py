import dataclasses
import pathlib
from typing import Self

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval import log as log_lib
from pseval import provenance as provenance_lib

# The length of each case's shortest scored prefix, a column of the test split only. It is 1
# except on the test cases running across the split separation, whose prefixes ending before it
# would be predicted with training data from their future.
_SHORTEST_PREFIX_LENGTH = '_shortest_prefix_length'


def write_split(
    events: pd.DataFrame,
    path: pathlib.Path,
    provenance: provenance_lib.Provenance,
    *,
    shortest_prefix_lengths: pd.Series | None = None,
) -> None:
    """Write one split of a benchmark.

    Args:
        events: The split's events, each case's rows consecutive and in time order.
        path: Destination file.
        provenance: The benchmark's provenance, stored in the split's metadata.
        shortest_prefix_lengths: The shortest scored prefix length of every case, indexed by case,
            stored for the test split.
    """
    if shortest_prefix_lengths is not None:
        events = events.assign(
            **{_SHORTEST_PREFIX_LENGTH: events['case_id'].map(shortest_prefix_lengths)}
        )
    table = pa.Table.from_pandas(events, preserve_index=False)
    pq.write_table(table.cast(provenance.stamp(table.schema)), path)


def read_split(path: pathlib.Path) -> log_lib.Log:
    """Read one split written by `write_split`, without the shortest scored prefix lengths.

    Args:
        path: The split file.

    Returns:
        log_lib.Log: The split's events.
    """
    events = pd.read_parquet(path)
    return log_lib.Log(events.drop(columns=_SHORTEST_PREFIX_LENGTH, errors='ignore'))


@dataclasses.dataclass(frozen=True, eq=False)
class TestSet:
    """The test split and the prefixes scored on it.

    Attributes:
        log: The test split.
        shortest_prefix_lengths: `[cases]` the length of each case's shortest scored prefix, in
            case order.
    """

    log: log_lib.Log
    shortest_prefix_lengths: np.ndarray

    @classmethod
    def read(cls, path: pathlib.Path) -> Self:
        """Read a test split written by `write_split` with its shortest scored prefix lengths.

        Args:
            path: The test split file.

        Returns:
            TestSet: The test split and the shortest scored prefix length of each case.
        """
        events = pd.read_parquet(path)
        first_rows = events['case_id'].ne(events['case_id'].shift()).to_numpy()
        shortest_lengths = events.loc[first_rows, _SHORTEST_PREFIX_LENGTH].to_numpy(np.int64)
        return cls(
            log=log_lib.Log(events.drop(columns=_SHORTEST_PREFIX_LENGTH)),
            shortest_prefix_lengths=shortest_lengths,
        )

    def prefix_refs(self) -> list[log_lib.PrefixRef]:
        """Every scored test prefix, in log order, each case's from its shortest scored one.

        Returns:
            list[log_lib.PrefixRef]: The prefixes a model is asked about and scored on.
        """
        return self.log.prefix_refs(shortest_lengths=self.shortest_prefix_lengths)
