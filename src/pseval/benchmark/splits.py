import dataclasses
import pathlib
from typing import Self

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pseval import data
from pseval import record as record_lib

# The length of each case's shortest scored prefix, a column of the test split only. It is 1
# except on the test cases running across the split separation, whose prefixes ending before it
# would be predicted with training data from their future.
_SHORTEST_PREFIX_LENGTH = '_shortest_prefix_length'


def write_split(
    events: pd.DataFrame,
    path: pathlib.Path,
    record: record_lib.Record,
    *,
    shortest_prefix_lengths: pd.Series | None = None,
) -> None:
    """Write one split of a benchmark.

    Args:
        events: The split's events, each case's rows consecutive and in time order.
        path: Destination file.
        record: The benchmark's record, stored in the split's metadata.
        shortest_prefix_lengths: The shortest scored prefix length of every case, indexed by case,
            stored for the test split.
    """
    if shortest_prefix_lengths is not None:
        events = events.assign(
            **{_SHORTEST_PREFIX_LENGTH: events[data.CASE_KEY].map(shortest_prefix_lengths)}
        )
    table = pa.Table.from_pandas(events, preserve_index=False)
    pq.write_table(table.cast(record.attach_to(table.schema)), path)


def read_split(path: pathlib.Path) -> data.Log:
    """Read one split written by `write_split`, without the shortest scored prefix lengths.

    Args:
        path: The split file.

    Returns:
        data.Log: The split's events.
    """
    events = pd.read_parquet(path)
    return data.Log(events.drop(columns=_SHORTEST_PREFIX_LENGTH, errors='ignore'))


@dataclasses.dataclass(frozen=True, eq=False)
class TestSet:
    """The test split and the prefixes scored on it.

    Attributes:
        log: The test split.
        shortest_prefix_lengths: `[cases]` the length of each case's shortest scored prefix, in
            case order.
    """

    log: data.Log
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
        first_rows = events[data.CASE_KEY].ne(events[data.CASE_KEY].shift()).to_numpy()
        shortest_lengths = events.loc[first_rows, _SHORTEST_PREFIX_LENGTH].to_numpy(np.int64)
        return cls(
            log=data.Log(events.drop(columns=_SHORTEST_PREFIX_LENGTH)),
            shortest_prefix_lengths=shortest_lengths,
        )

    def prefixes(self) -> list[data.Prefix]:
        """Every scored test prefix, in log order, each case's from its shortest scored one.

        Returns:
            list[data.Prefix]: The prefixes a model is asked about and scored on.
        """
        return self.log.prefixes(shortest_lengths=self.shortest_prefix_lengths)
