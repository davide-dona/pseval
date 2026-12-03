import dataclasses
import pathlib
from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
import pyarrow as pa

from pseval import artifact
from pseval import log as log_lib
from pseval import provenance as provenance_lib
from pseval.metrics import catalog
from pseval.scoring import summary as summary_lib

# The scores file: one row per test prefix, every metric a column.
SCHEMA = pa.schema(
    [
        *artifact.PREFIX_FIELDS,
        ('suffix_length', pa.int64()),
        *((name, pa.float64()) for name in catalog.METRIC_NAMES),
    ]
)


class ScoresWriter(artifact.ArtifactWriter):
    """A scores file, open for writing, its provenance naming the model, the benchmark, and the
    generations file that were scored.

    Used as a context manager, replacing the destination only once writing succeeds.
    """

    # Rows buffered before a block of the scores file is written.
    _BLOCK_ROWS = 16_384

    def __init__(self, path: pathlib.Path, provenance: provenance_lib.Provenance) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model, the benchmark, and the generations file that were scored.
        """
        super().__init__(path=path, provenance=provenance, schema=SCHEMA)
        self._buffered: list[pd.DataFrame] = []

    def write(
        self,
        prefix_refs: Sequence[log_lib.PrefixRef],
        suffix_lengths: np.ndarray,
        metrics: pd.DataFrame,
    ) -> None:
        """Append scored prefixes, one row each.

        A block is written once at least `_BLOCK_ROWS` rows are buffered.

        Args:
            prefix_refs: The scored prefixes.
            suffix_lengths: `[prefixes]` the length of each prefix's observed suffix.
            metrics: One row per prefix, one column per `METRIC_NAMES` entry.
        """
        keys = pd.DataFrame(
            artifact.encode_prefix_refs(prefix_refs) | {'suffix_length': np.asarray(suffix_lengths)}
        )
        self._buffered.append(pd.concat([keys, metrics.reset_index(drop=True)], axis=1))
        if sum(map(len, self._buffered)) >= self._BLOCK_ROWS:
            self._flush()

    def _finish(self) -> None:
        """Write the rows still buffered as the last block."""
        if self._buffered:
            self._flush()

    def _flush(self) -> None:
        """Write the buffered rows as one block and empty the buffer."""
        rows = pd.concat(self._buffered, ignore_index=True)
        self._write_table(pa.Table.from_pandas(rows, schema=SCHEMA, preserve_index=False))
        self._buffered = []


@dataclasses.dataclass(frozen=True, eq=False)
class Scores:
    """The contents of a scores file.

    Attributes:
        frame: One row per test prefix: `case_id`, `prefix_length`, `suffix_length`, then every
            `METRIC_NAMES` column.
        provenance: Where the scores come from.
    """

    frame: pd.DataFrame
    provenance: provenance_lib.Provenance

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Read a scores file written by `ScoresWriter`.

        Args:
            path: The scores file.

        Returns:
            Scores: Every row of the file and its provenance.

        Raises:
            ValueError: If the file's columns are not `SCHEMA`, or it holds no pseval provenance.
        """
        with artifact.ArtifactReader(path=pathlib.Path(path), schema=SCHEMA) as reader:
            return cls(frame=reader.read_table().to_pandas(), provenance=reader.provenance)

    def summary(self) -> summary_lib.Summary:
        """Equal-weight means overall, by prefix length, and by true suffix length."""
        return summary_lib.summarize(frame=self.frame, names=list(catalog.METRIC_NAMES))
